"""
在 pycaret 環境(conda env: neuropredictor-tool)執行這支程式。

讀取 pos_add.fasta(已知為神經肽, label=1) / neg_add.fasta(已知為非神經肽, label=0)
兩個新序列檔，跑跟 gui_prediction/predict.py 完全一致的 Lv1 base learner ->
Lv2 RandomForest stacking pipeline算出每條序列的機率，再用這兩個檔案本身已知的
正負標籤，以 MLProcess/Scoring.py 計算 accuracy / auc / mcc。

前提：跟 gui_prediction/predict.py 一樣，所有序列的 LLM embedding 都要先用
precompute_embedding_add.py(在有 torch 的環境，例如 conda env: base)算好、
存進快取 csv；這支程式只會讀快取，完全不會 import torch，可以在沒有 torch 的
舊環境(neuropredictor-tool)裡執行。

流程：
  1. 讀 pos_add.fasta / neg_add.fasta，組成 dataDict = {0: negSeqDict, 1: posSeqDict, -1: None}
  2. 用跟訓練時完全相同的 iFeature/pFeature/ampFeature/ovpFeature 子特徵 +
     10 個 LLM embedding 算出原始數值，並用訓練時存好的 standardScaler 手動做
     跟訓練一致的 z-score normalization
  3. 對每個 feature type，載入對應的 Lv1 finalized base learner，產生 70 個
     meta-feature(跟 Lv2_best/standard/rf_final.pkl 訓練時用的 70 個欄位一致)
  4. 載入分數最高的 Lv2 RandomForest stacking model
     (data/finalModel_emb/Lv2_best/standard/rf_final.pkl)做最終預測
  5. 輸出每條序列的機率與陽性(神經肽)/陰性判定，並用 pos_add/neg_add 本身的標籤
     算出 accuracy / auc / mcc(MLProcess/Scoring.py)

用法:
  conda run -n neuropredictor-tool python mainProgram/NeuroP_Stacking_prediction/predict_and_score.py \
      [pos_add.fasta路徑] [neg_add.fasta路徑] [逐筆預測輸出csv路徑(可省略)]
  預設路徑:
    pos_add.fasta: mainProgram/NeuroP_Stacking_prediction/pos_add.fasta
    neg_add.fasta: mainProgram/NeuroP_Stacking_prediction/neg_add.fasta
    輸出: mainProgram/NeuroP_Stacking_prediction/predict_result.csv
"""
import sys
import os
import pickle
import warnings

warnings.filterwarnings('ignore')

# 把使用者傳進來的相對路徑先轉成絕對路徑：import config 會把工作目錄切到 mainProgram/，
# 之後再解析相對路徑會解析錯地方。
_origCwd = os.getcwd()
_cliArgList = [os.path.abspath(os.path.join(_origCwd, arg)) for arg in sys.argv[1:]]

_scriptDir = os.path.dirname(os.path.abspath(__file__))
_guiPredDir = os.path.join(os.path.dirname(_scriptDir), 'gui_prediction')
sys.path.insert(0, _guiPredDir)
import config  # 共用 gui_prediction/config.py 的路徑設定與 buildMinimalFeatureDict

import pandas as pd
from userPackage.LoadDataset import LoadDataset
from userPackage.Package_Encode import EncodeAllFeatures
from MLProcess.PycaretWrapper import PycaretWrapper
from MLProcess.Predict import Predict
from MLProcess.Scoring import Scoring


def dropNonStandardAaSequences(seqDict, label):
    """devPackage/PackagePFeature.py 的 QSO()(跟同檔案 SER/SEP/SE 不同)沒有擋非標準胺基酸，
    readFasta 把非標準字元轉成的 '-' 會讓 QSO 查表直接 KeyError，所以在這裡先過濾掉、印警告。"""
    validSeqDict = {}
    for name, seq in seqDict.items():
        if '-' in seq:
            print(f"[跳過] {label} {name}: 序列含有非標準胺基酸字元(含 '-')，PFeature.QSO 無法處理: {seq}")
            continue
        validSeqDict[name] = seq
    return validSeqDict


def encodeAndNormalize(posSeqDict, negSeqDict):
    """用已知標籤的 pos/neg 序列算出 70 個 meta-feature 需要的所有原始欄位，
    回傳 (normalizedDf, yLabels)，yLabels 是跟訓練/evaluation一致的 1(陽性)/0(陰性)。"""
    allSeqDict = {**negSeqDict, **posSeqDict}
    blockSize = max(len(seq) for seq in allSeqDict.values())
    dataDict = {0: negSeqDict, 1: posSeqDict, -1: None}

    encodeObj = EncodeAllFeatures()
    encodeObj.featureDict = config.buildMinimalFeatureDict(blockSize=blockSize)
    rawDf = encodeObj.dataEncodeOutPut(dataDict=dataDict)
    yLabels = rawDf['y']
    rawDf = rawDf.drop(columns=['y'])

    with open(config.STANDARD_SCALER_PATH, 'rb') as f:
        scaler = pickle.load(f)
    fullRawColumnList = config.readCsvHeaderColumns(config.ENCODE_TRAIN_CSV_PATH)
    colPosMap = {col: i for i, col in enumerate(fullRawColumnList)}

    missingColumnList = [c for c in rawDf.columns if c not in colPosMap]
    if missingColumnList:
        raise RuntimeError(
            f"有 {len(missingColumnList)} 個欄位在訓練時的 encode 表格裡找不到，"
            f"無法對齊 scaler: {missingColumnList[:10]}")

    normalizedDf = pd.DataFrame(index=rawDf.index)
    for col in rawDf.columns:
        pos = colPosMap[col]
        normalizedDf[col] = ((rawDf[col].astype(float) - scaler.mean_[pos]) / scaler.scale_[pos]).round(5)
    return normalizedDf, yLabels


def buildMetaFeatureMatrix(normalizedDf):
    """對每個 feature type 載入對應的 Lv1 base learner，組出 70 欄的 meta-feature 矩陣。"""
    metaFeatureColumnOrder = config.readCsvHeaderColumns(config.LV2_TRAIN_F70_PATH)

    typeToModelList = {}
    for col in metaFeatureColumnOrder:
        typeName, modelName = col.rsplit('.', 1)
        typeToModelList.setdefault(typeName, []).append(modelName)

    metaFeatureMatrix = pd.DataFrame(index=normalizedDf.index)
    for typeName, modelNameList in typeToModelList.items():
        typeCsvPath = os.path.join(config.FILTERED_TRAIN_DIR, f'{typeName}.csv')
        typeColumnList = config.readCsvHeaderColumns(typeCsvPath)
        Xtype = normalizedDf[typeColumnList]

        modelFolder = os.path.join(config.TUNE_MODEL_EMB_DIR, typeName.replace('.', '_'))
        modelList = PycaretWrapper().doLoadModel(modelFolder, fileNameList=modelNameList, b_isFinalizedModel=True)

        predObj = Predict(dataX=Xtype, modelList=modelList)
        _, probVectorList = predObj.doPredict()
        for modelName, probVector in zip(modelNameList, probVectorList):
            metaFeatureMatrix[f'{typeName}.{modelName}'] = probVector
        print(f"[Lv1] {typeName}: 已用 {modelNameList} 產生 meta-feature")

    return metaFeatureMatrix[metaFeatureColumnOrder]


def predictWithLv2(metaFeatureMatrix):
    modelList = PycaretWrapper().doLoadModel(
        config.LV2_BEST_MODEL_DIR, fileNameList=[config.LV2_MODEL_NAME], b_isFinalizedModel=True)
    predObj = Predict(dataX=metaFeatureMatrix, modelList=modelList)
    predVectorList, probVectorList = predObj.doPredict()
    return predVectorList, probVectorList


def main():
    posFastaPath = _cliArgList[0] if len(_cliArgList) > 0 else os.path.join(_scriptDir, 'pos_add.fasta')
    negFastaPath = _cliArgList[1] if len(_cliArgList) > 1 else os.path.join(_scriptDir, 'neg_add.fasta')
    outputCsvPath = _cliArgList[2] if len(_cliArgList) > 2 else os.path.join(_scriptDir, 'predict_result.csv')

    ldObj = LoadDataset(minSeqLength=config.MIN_SEQ_LENGTH)
    posSeqDict = ldObj.readFasta(posFastaPath)
    negSeqDict = ldObj.readFasta(negFastaPath)
    print(f"讀到 {len(posSeqDict)} 條正樣本({posFastaPath})、{len(negSeqDict)} 條負樣本({negFastaPath})")
    posSeqDict = dropNonStandardAaSequences(posSeqDict, '正樣本')
    negSeqDict = dropNonStandardAaSequences(negSeqDict, '負樣本')
    if not posSeqDict and not negSeqDict:
        print("沒有讀到任何有效序列，結束。")
        return

    print("計算特徵並做 normalization...")
    normalizedDf, yLabels = encodeAndNormalize(posSeqDict, negSeqDict)

    print("計算 Lv1 base learner 的 meta-feature...")
    metaFeatureMatrix = buildMetaFeatureMatrix(normalizedDf)

    print(f"用 Lv2 stacking '{config.LV2_MODEL_NAME}' 模型做最終預測...")
    predVectorList, probVectorList = predictWithLv2(metaFeatureMatrix)

    seqMap = {**negSeqDict, **posSeqDict}
    resultDf = pd.DataFrame({
        'id': metaFeatureMatrix.index,
        'sequence': [seqMap[name] for name in metaFeatureMatrix.index],
        'label': yLabels.values,
        'probability': probVectorList[0],
        'prediction': predVectorList[0],
    })
    resultDf.to_csv(outputCsvPath, index=False)
    print(f"逐筆預測結果已輸出到 {outputCsvPath}")

    scoreDf = Scoring(predVectorList, probVectorList, yLabels, modelNameList=[config.LV2_MODEL_NAME]).doScoring()
    print("\n=== pos_add.fasta / neg_add.fasta 評分結果 ===")
    print(scoreDf[['accuracy', 'auc', 'mcc']].to_string())


if __name__ == '__main__':
    main()
