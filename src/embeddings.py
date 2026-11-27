import os
import numpy as np
from sentence_transformers import SentenceTransformer

                                                            
MODEL_NAME = os.getenv("SHOP_EMBEDDING_MODEL", "intfloat/multilingual-e5-small")

class ReviewEmbedder:
    def __init__(self, device=None, model_name=None):
        self.model_name = model_name or MODEL_NAME
        self.model = SentenceTransformer(self.model_name, device=device)

    def encode_passages(self, texts, batch_size=64):
        texts = [f"passage: {text}" for text in texts]
        vectors = self.model.encode(texts, batch_size=batch_size,
            show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True)
        return np.asarray(vectors, dtype=np.float32)

    def encode_query(self, query):
        vector = self.model.encode([f"query: {query}"], convert_to_numpy=True,
            normalize_embeddings=True)
        return np.asarray(vector, dtype=np.float32)
