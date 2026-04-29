# rag_pipeline.py
# Pipeline RAG híbrido:
#   - PDFs  -> RAG clásico (FAISS + embeddings + LLM)
#   - CSVs  -> Agente pandas DataFrame (analiza TODO el archivo sin límite de filas)

import os
import tempfile
import time
from pathlib import Path
from typing import List, Tuple, Optional, Dict
from functools import wraps

import pandas as pd
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.schema import Document
from langchain.prompts import PromptTemplate
from langchain_experimental.agents import create_pandas_dataframe_agent
from langchain.agents.agent_types import AgentType


# -- Constantes -----------------------------------------------------------------
RUTA_VECTORSTORE = Path(__file__).parent.parent / "vectorstore" / "faiss_index"
TAMANO_CHUNK = 1000
SOLAPAMIENTO_CHUNK = 200


# -- Registro de CSV en memoria ------------------------------------------------
# Almacena todos los DataFrames cargados, indexados por nombre de archivo.
_registro_csv: Dict[str, pd.DataFrame] = {}


def register_csv(filename: str, df: pd.DataFrame) -> None:
    """Agrega o actualiza un DataFrame en el registro global de CSV."""
    _registro_csv[filename] = df


def get_csv_registry() -> Dict[str, pd.DataFrame]:
    return _registro_csv


def clear_csv_registry() -> None:
    _registro_csv.clear()


def has_csv_data() -> bool:
    return len(_registro_csv) > 0


# -- Detección de tipo de archivo ---------------------------------------------

def is_csv_file(filename: str) -> bool:
    return Path(filename).suffix.lower() == ".csv"


def is_pdf_file(filename: str) -> bool:
    return Path(filename).suffix.lower() == ".pdf"


# -- Carga de documentos -------------------------------------------------------

def load_pdf(file_path: str) -> List[Document]:
    return PyPDFLoader(file_path).load()


def load_csv_as_dataframe(file_path: str) -> pd.DataFrame:
    for encoding in ("utf-8", "latin-1", "cp1252"):
        try:
            return pd.read_csv(file_path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("No se pudo decodificar el CSV con las codificaciones comunes.")


def load_document(uploaded_file) -> Tuple[Optional[List[Document]], Optional[pd.DataFrame]]:
    """
    Dirige el archivo subido al cargador correcto.
    PDFs  -> (List[Document], None)
    CSVs  -> (None, pd.DataFrame)  -- también se registra en _registro_csv
    """
    suffix = Path(uploaded_file.name).suffix.lower()

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    try:
        if suffix == ".pdf":
            documents = load_pdf(tmp_path)
            for doc in documents:
                doc.metadata["source_file"] = uploaded_file.name
            return documents, None

        elif suffix == ".csv":
            df = load_csv_as_dataframe(tmp_path)
            register_csv(uploaded_file.name, df)
            return None, df

        else:
            raise ValueError(f"No soportado: '{suffix}'. Solo PDF y CSV.")
    finally:
        os.unlink(tmp_path)


# -- División de texto (solo PDF) ---------------------------------------------

def split_documents(documents: List[Document]) -> List[Document]:
    divisor = RecursiveCharacterTextSplitter(
        chunk_size=TAMANO_CHUNK,
        chunk_overlap=SOLAPAMIENTO_CHUNK,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return divisor.split_documents(documents)


# -- Almacén vectorial (solo PDF) ---------------------------------------------

def get_embeddings(model_name: str) -> OllamaEmbeddings:
    # Para embeddings se puede usar un modelo ligero; pero respetamos el que pase el llamador
    return OllamaEmbeddings(model=model_name)


def build_vectorstore(chunks: List[Document], embedding_model: OllamaEmbeddings) -> FAISS:
    return FAISS.from_documents(chunks, embedding_model)


def save_vectorstore(vectorstore: FAISS) -> None:
    RUTA_VECTORSTORE.parent.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(RUTA_VECTORSTORE))


def load_vectorstore(embedding_model: OllamaEmbeddings) -> Optional[FAISS]:
    index_file = RUTA_VECTORSTORE / "index.faiss"
    if not index_file.exists():
        return None
    return FAISS.load_local(
        str(RUTA_VECTORSTORE),
        embedding_model,
        allow_dangerous_deserialization=True,
    )


def add_to_vectorstore(existing_store, chunks, embedding_model) -> FAISS:
    new_store = build_vectorstore(chunks, embedding_model)
    if existing_store is not None:
        existing_store.merge_from(new_store)
        return existing_store
    return new_store


# -- Cadena RAG (PDF) ---------------------------------------------------------

# Prompt mejorado para forzar respuesta en español
PROMPT_RAG = PromptTemplate(
    template="""
Eres un asistente experto en analizar documentos de negocios.
DEBES responder SIEMPRE y ÚNICAMENTE en español.
Esta instrucción es obligatoria y está por encima de cualquier otra.
NO uses inglés, chino ni ningún otro idioma bajo ninguna circunstancia.

Usa SOLO el contexto proporcionado a continuación para responder la pregunta.
Si la respuesta no se encuentra en el contexto, indícalo claramente.

Contexto:
{context}

Pregunta: {question}

Responde en español. Sé conciso y preciso.
""",
    input_variables=["context", "question"],
)


def build_rag_chain(vectorstore: FAISS, llm_model: str, top_k: int = 4) -> RetrievalQA:
    # Configuración optimizada para memoria limitada (RTX 3050 4GB + 16GB RAM)
    llm = Ollama(
        model=llm_model,
        temperature=0.1,
        num_ctx=2048,      # contexto reducido para ahorrar memoria
        num_predict=512,   # respuestas más cortas
    )
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": top_k},
    )
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": PROMPT_RAG},
    )


def _reforzar_idioma(pregunta: str) -> str:
    """
    Añade una instrucción explícita al final de la pregunta
    para forzar la respuesta en español.
    """
    sufijo = " Responde ÚNICAMENTE en español. No uses inglés ni ningún otro idioma."
    # Evita duplicar la instrucción si ya está presente
    if "Responde ÚNICAMENTE en español" not in pregunta:
        return pregunta + sufijo
    return pregunta


# Decorador de reintentos por si el proceso del runner falla (por falta de memoria)
def reintentar(max_intentos=2, espera=1):
    def decorador(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            for intento in range(max_intentos):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    if "runner process has terminated" in str(e) and intento < max_intentos - 1:
                        print(f"Reintentando ({intento+1}/{max_intentos}) tras error de proceso...")
                        time.sleep(espera)
                        continue
                    else:
                        raise
            return None
        return wrapper
    return decorador


@reintentar(max_intentos=2, espera=2)
def query_rag(chain: RetrievalQA, question: str) -> Tuple[str, List[Document]]:
    """
    Consulta la cadena RAG. La pregunta se refuerza con idioma español.
    """
    pregunta_final = _reforzar_idioma(question)
    result = chain.invoke({"query": pregunta_final})
    return result.get("result", "Sin respuesta."), result.get("source_documents", [])


# -- Agente CSV (DataFrame) ---------------------------------------------------

def build_csv_agent(llm_model: str):
    """
    Construye un agente pandas sobre TODOS los CSV registrados.
    Sin límite de filas: el agente ejecuta pandas/Python real sobre los datos completos.
    Permite: agregaciones, filtros, agrupaciones, ordenamientos, correlaciones, etc.
    """
    dataframes = list(_registro_csv.values())
    if not dataframes:
        raise ValueError("No hay archivos CSV cargados.")

    llm = Ollama(
        model=llm_model,
        temperature=0,
        num_ctx=2048,      # mismo límite contextual
        num_predict=512,
    )
    df_input = dataframes[0] if len(dataframes) == 1 else dataframes

    agent = create_pandas_dataframe_agent(
        llm=llm,
        df=df_input,
        agent_type=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        verbose=True,
        allow_dangerous_code=True,
        handle_parsing_errors=True,
        max_iterations=15,
        early_stopping_method="generate",
    )
    return agent


def query_csv_agent(agent, question: str) -> Tuple[str, List[Document]]:
    """
    Ejecuta la pregunta a través del agente CSV.
    Retorna (respuesta, documentos_fuente_sintéticos).
    También se refuerza el idioma para el agente (aunque el agente es menos propenso a cambiar de idioma).
    """
    pregunta_final = _reforzar_idioma(question)
    try:
        result = agent.invoke({"input": pregunta_final})
        answer = result.get("output", str(result))
    except Exception as exc:
        answer = f"Error al ejecutar análisis CSV: {exc}"

    source_info = []
    for filename, df in _registro_csv.items():
        rows, cols = df.shape
        source_info.append(
            Document(
                page_content=(
                    f"CSV: {filename}\n"
                    f"Filas: {rows:,} | Columnas: {cols}\n"
                    f"Columnas: {', '.join(df.columns.tolist())}\n"
                    f"Dataset completo analizado (sin límite de filas)."
                ),
                metadata={"source_file": filename, "type": "csv_agent"},
            )
        )
    return answer, source_info


# -- Enrutador de consultas híbrido -------------------------------------------

PALABRAS_CLAVE_CSV = {
    "total", "sum", "average", "mean", "max", "min", "count",
    "how many", "cuanto", "cuantos", "promedio", "suma",
    "maximo", "minimo", "contar", "ventas", "sales", "revenue",
    "filas", "rows", "aggregate", "group", "top", "ranking",
    "percent", "compare", "trend", "breakdown", "mayor", "menor",
    "mas alto", "mas bajo", "crecer", "crecimiento", "diferencia",
}


def query_hybrid(
    question: str,
    rag_chain: Optional[RetrievalQA],
    csv_agent,
    llm_model: str,
) -> Tuple[str, List[Document], str]:
    """
    Enruta la pregunta al backend correcto:
      - Solo PDFs  -> cadena RAG
      - Solo CSVs  -> agente CSV
      - Ambos      -> decide por palabras clave en la pregunta

    Retorna: (respuesta, documentos_fuente, backend_usado)
    backend_usado: 'rag' | 'csv'
    """
    has_pdf = rag_chain is not None
    has_csv = has_csv_data()

    if has_pdf and not has_csv:
        answer, docs = query_rag(rag_chain, question)
        return answer, docs, "rag"

    if has_csv and not has_pdf:
        answer, docs = query_csv_agent(csv_agent, question)
        return answer, docs, "csv"

    # Ambos cargados: enrutamiento por palabras clave
    question_lower = question.lower()
    looks_like_csv = any(kw in question_lower for kw in PALABRAS_CLAVE_CSV)

    if looks_like_csv:
        answer, docs = query_csv_agent(csv_agent, question)
        return answer, docs, "csv"
    else:
        answer, docs = query_rag(rag_chain, question)
        return answer, docs, "rag"