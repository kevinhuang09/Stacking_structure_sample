"""
在有 torch/transformers 的環境(例如 conda env: base)執行這支程式。

讀取 pos_add.fasta / neg_add.fasta 兩個新序列檔，把每條序列缺少的 LLM embedding
(ESM/T5/Bert/ProteinGLM)算好，寫進跟訓練共用的快取 csv(data/param/
NeuroP_1_llmEmbedding_*_cache.csv)，以序列內容本身當 key，所以算過一次之後
不論在哪個資料夾都能命中快取。

跑完這支程式後，才能切到 pycaret 環境(conda env: neuropredictor-tool)執行
predict_and_score.py；predict_and_score.py 只會讀快取，完全不會 import torch。

用法:
  conda run -n base python mainProgram/NeuroP_Stacking_prediction/precompute_embedding_add.py \
      [pos_add.fasta路徑] [neg_add.fasta路徑]
  預設路徑: mainProgram/NeuroP_Stacking_prediction/pos_add.fasta / neg_add.fasta

注意：ProteinGLM_10B_mlm / ESM_3B 都是數十億參數的大型模型，第一次執行需要下載模型權重
(數十 GB)並用 GPU 推論，請確保網路與硬碟空間足夠、且目前 GPU 沒有被其他程式佔滿。
"""
import sys
import os

_origCwd = os.getcwd()
_cliArgList = [os.path.abspath(os.path.join(_origCwd, arg)) for arg in sys.argv[1:]]

_scriptDir = os.path.dirname(os.path.abspath(__file__))
_guiPredDir = os.path.join(os.path.dirname(_scriptDir), 'gui_prediction')
sys.path.insert(0, _guiPredDir)
import config  # 共用 gui_prediction/config.py 的路徑設定與 buildLlmEmbeddingDict

from userPackage.LoadDataset import LoadDataset
from userPackage.FeatureStat_llmEmbedding import LLMEmbeddingFeature


def dropNonStandardAaSequences(seqDict, label):
    """跟 predict_and_score.py 用同一個過濾規則：devPackage/PackagePFeature.py 的 QSO() 沒有擋非標準
    胺基酸，readFasta 把非標準字元轉成的 '-' 到了 predict_and_score.py 會讓 QSO 查表 KeyError，這裡先
    用同樣規則過濾掉，確保兩支程式看到的序列集合一致(否則 embedding 快取算的序列跟實際評分用的序列不同)。"""
    validSeqDict = {}
    for name, seq in seqDict.items():
        if '-' in seq:
            print(f"[跳過] {label} {name}: 序列含有非標準胺基酸字元(含 '-')，PFeature.QSO 無法處理: {seq}")
            continue
        validSeqDict[name] = seq
    return validSeqDict


def main():
    posFastaPath = _cliArgList[0] if len(_cliArgList) > 0 else os.path.join(_scriptDir, 'pos_add.fasta')
    negFastaPath = _cliArgList[1] if len(_cliArgList) > 1 else os.path.join(_scriptDir, 'neg_add.fasta')

    ldObj = LoadDataset(minSeqLength=config.MIN_SEQ_LENGTH)
    posSeqDict = ldObj.readFasta(posFastaPath)
    negSeqDict = ldObj.readFasta(negFastaPath)
    print(f"讀到 {len(posSeqDict)} 條正樣本({posFastaPath})、{len(negSeqDict)} 條負樣本({negFastaPath})")
    posSeqDict = dropNonStandardAaSequences(posSeqDict, '正樣本')
    negSeqDict = dropNonStandardAaSequences(negSeqDict, '負樣本')

    seqDict = {**posSeqDict, **negSeqDict}
    if not seqDict:
        print("沒有讀到任何有效序列，結束。")
        return

    blockSize = max(len(seq) for seq in seqDict.values())
    print(f"共 {len(seqDict)} 條序列需要確認/計算 embedding，blockSize={blockSize}")
    print(f"需要的 embedding 類型: {list(config.REQUIRED_LLM_EMBEDDING_DICT.keys())}")

    llmEmbeddingDict = config.buildLlmEmbeddingDict(blockSize=blockSize)
    LLMEmbeddingFeature(seqDict, llmEmbeddingDict)

    print("embedding 快取已計算/確認完成，可以切到 pycaret 環境"
          "(conda env: neuropredictor-tool)執行 predict_and_score.py 了")


if __name__ == '__main__':
    main()
