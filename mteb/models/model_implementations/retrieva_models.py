from mteb.models.model_meta import ModelMeta
from mteb.models.sentence_transformer_wrapper import SentenceTransformerEncoderWrapper

# https://huggingface.co/retrieva-jp/amber-base/blob/main/mteb/models/retrieva_en.py
AMBER_EN_PROMPTS = {
    "STS": "Represent the sentence for retrieving duplicate sentences:\n",
    "Summarization": "Represent the news article or news title for retrieval:\n",
    "BitextMining": "Represent the sentence\n",
    "Classification": "Represent the sentence for retrieving the sentence belonging to the same category:\n",
    "MultilabelClassification": "Represent the sentence for retrieving the sentence belonging to the same category:\n",
    "Clustering": "Represent the sentence to find similar sentences:\n",
    "PairClassification": "Represent the sentence for retrieving duplicate sentences:\n",
    "Reranking-query": "Represent the question:\n",
    "Reranking-document": "Represent the following text:\n",
    "Retrieval-query": "Represent the question:\n",
    "Retrieval-document": "Represent the following text:\n",
    "InstructionRetrieval": "Retrieve text based on user query:\n",
}

AMBER_CITATION = r"""@inproceedings{katsumata_amber_2025,
  author = {勝又智 and 木村大翼 and 西鳥羽二郎},
  booktitle = {言語処理学会第31回年次大会発表論文集},
  title = {インストラクションと複数タスクを利用した日本語向け分散表現モデルの構築},
  year = {2025},
}"""

retrieva_amber_large = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    loader_kwargs=dict(model_prompts=AMBER_EN_PROMPTS),
    name="retrieva-jp/amber-large",
    model_type=["dense"],
    languages=["jpn-Jpan", "eng-Latn"],
    open_weights=True,
    revision="ebee01d957a270b0df6f070d236acf48f3873439",
    release_date="2025-03-07",
    n_parameters=314_611_968,
    n_embedding_parameters=78_643_200,
    memory_usage_mb=600,
    embed_dim=768,
    license="apache-2.0",
    max_tokens=512,
    reference="https://huggingface.co/retrieva-jp/amber-large",
    similarity_fn_name="cosine",
    framework=["PyTorch", "Sentence Transformers", "safetensors"],
    use_instructions=True,
    superseded_by=None,
    training_datasets=None,
    adapted_from="sbintuitions/modernbert-ja-310m",
    public_training_code=None,
    public_training_data=None,
    citation=AMBER_CITATION,
)
