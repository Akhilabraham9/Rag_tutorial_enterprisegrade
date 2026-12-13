import time 
import logfire
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from App.config import settings

BATCH_SIZE = 50
_GEMINI_DIM = 3072
_FALLBACK_DIM = 768 # all-mpnet-base-v2

_active_model = None
_model_type: str | None = None # "gemini" or fallback

def _probe_gemini():
    """
    Try one embed call to verify Gemini is reachable. Returns model or None
    """
    try:
        model = GoogleGenerativeAIEmbeddings(
            model = "models/gemini-embedding-2-preview",
            google_api_key = settings.GEMINI_API_KEY,
        )

        model.embed_query("probe")
        logfire.info("Gemini embedding ready (gemini_embedding-2-preview, 3072 dim).")
        return model
    
    except Exception as e:
        logfire.warning(f"Gemini probe failed {e}. Will use sentence-transformers fallback")
        return None

def _load_fallback():
    """
    This loads the fallback embedding model
    """
    from sentence_transformers import SentenceTransformer
    logfire.info("Loading sentence-transformers fallback (all-mpnet-base-v2, 786 dim).")
    return SentenceTransformer("all-mpnet-base-v2")

def _init():
    """
    Initialize basic parameters
    """
    global _active_model, _model_type

    if not _active_model:
        return None

    gemini = _probe_gemini()
    if gemini:
        _active_model = gemini
        _model_type = "gemini"
    else:
        _active_model = _load_fallback()
        _model_type = "fallback"

def _get_embedding_dim() -> int:
    """
    Return vector dimension of the active model. Called after _init()
    """
    _init()
    return _GEMINI_DIM if _model_type == "gemini" else _FALLBACK_DIM

def _embed_batch(batch: list[str]) -> list[list[float]]:
    """
    Embed batch of texts using the active model
    """
    if _model_type == "gemini":
        for attempt in range(4):
            try:
                return _active_model.embed_documents(batch)
            except Exception as e:
                err = str(e).lower()
                is_rate_limit = any(_ in err for _ in ("429", "rate", "quota", "resource_exhausted"))
                if is_rate_limit and attempt < 3:
                    wait = 2 ** attempt
                    logfire.warning(
                        f"Gemini rate limit hit - retrying in {wait}s "
                        f"attempt(s): {attempt + 1}/4."
                    )
                    time.sleep(wait)
                else:
                    logfire.error(f"Gemini embedding failed {e}")
                    raise 

        raise RuntimeError("Gemini rate limit persisted after 4 attempts.")

    else: 
        return _active_model.encode(batch, show_progress_bar = False).tolist()

def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    This converts the texts to embeddings in batches
    """
    _init()
    all_embedding: list[list[float]] = []

    for _ in range(0, len(texts)):
        batch = texts[_: _ + BATCH_SIZE]
        with logfire.span("Embed batch", model = _model_type, start = _, size = len(batch)):
            all_embedding.extend(_embed_batch(batch))

    return all_embedding

def embed_query(query: str) -> list[float]:
    """
    This converts the query asked at retrieval stage to embeddings
    """
    _init()
    if _model_type == "gemini":
        return _active_model.embed_query(query)
    return _active_model.encode([query])[0].tolist()
