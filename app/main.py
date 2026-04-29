# main.py

import streamlit as st

from rag_pipeline import (
    load_document,
    split_documents,
    get_embeddings,
    load_vectorstore,
    add_to_vectorstore,
    save_vectorstore,
    build_rag_chain,
    build_csv_agent,
    query_hybrid,
    get_csv_registry,
    clear_csv_registry,
    has_csv_data,
    is_csv_file,
    is_pdf_file,
)
from utils import (
    is_valid_file,
    is_valid_question,
    format_source_documents,
    get_page_label,
    get_session_defaults,
    append_chat_message,
    DEFAULT_MODELS,
)

# Configuración de página
st.set_page_config(
    page_title="Document Intelligence Assistant",
    page_icon="⚙️", 
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    /* Reset y fuentes */
    @import url('https://fonts.googleapis.com/css2?family=Inter:opsz,wght@14..32,300;14..32,400;14..32,500;14..32,600;14..32,700&display=swap');
    * {
        font-family: 'Inter', sans-serif;
    }
    body {
        background-color: #f8fafc;
    }
    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e2e8f0;
        padding: 1.5rem 1rem;
    }
    section[data-testid="stSidebar"] .stMarkdown,
    section[data-testid="stSidebar"] .stSelectbox,
    section[data-testid="stSidebar"] .stSlider {
        margin-bottom: 1rem;
    }
    .sidebar-section-title {
        font-size: 0.7rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748b;
        margin: 1rem 0 0.5rem 0;
    }
    /* Cabecera principal */
    .main-header {
        background: #ffffff;
        border-radius: 1rem;
        padding: 1.5rem 2rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        border: 1px solid #e2e8f0;
    }
    .main-header h1 {
        font-size: 1.8rem;
        font-weight: 600;
        color: #0f172a;
        margin: 0 0 0.25rem 0;
    }
    .main-header p {
        color: #475569;
        font-size: 0.9rem;
        margin: 0;
    }
    .badge-light {
        display: inline-block;
        background: #f1f5f9;
        padding: 0.2rem 0.8rem;
        border-radius: 2rem;
        font-size: 0.7rem;
        font-weight: 500;
        color: #334155;
        margin-bottom: 1rem;
    }
    /* Tarjetas de métricas */
    .metric-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 0.75rem;
        padding: 1rem;
        text-align: center;
        transition: 0.1s ease;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #3b82f6;
        line-height: 1.2;
    }
    .metric-label {
        font-size: 0.7rem;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748b;
        margin-top: 0.3rem;
    }
    /* Chat */
    .chat-message {
        display: flex;
        margin-bottom: 1rem;
        animation: fadeIn 0.2s ease;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(5px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .chat-message.user {
        justify-content: flex-end;
    }
    .chat-bubble {
        max-width: 75%;
        padding: 0.7rem 1rem;
        border-radius: 1.2rem;
        font-size: 0.9rem;
        line-height: 1.5;
        background: #f1f5f9;
        color: #0f172a;
        border: 1px solid #e2e8f0;
    }
    .user .chat-bubble {
        background: #3b82f6;
        border-color: #3b82f6;
        color: white;
    }
    .chat-avatar {
        width: 32px;
        height: 32px;
        background: #e2e8f0;
        border-radius: 50%;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        margin-right: 0.75rem;
        font-size: 0.8rem;
        font-weight: 600;
        color: #334155;
    }
    .user .chat-avatar {
        order: 2;
        margin-left: 0.75rem;
        margin-right: 0;
        background: #dbeafe;
        color: #1e40af;
    }
    /* Fuentes (source cards) */
    .source-card {
        background: #f8fafc;
        border-left: 3px solid #3b82f6;
        border-radius: 0.5rem;
        padding: 0.6rem 0.9rem;
        margin-bottom: 0.6rem;
    }
    .source-title {
        font-weight: 600;
        font-size: 0.75rem;
        color: #1e293b;
        margin-bottom: 0.2rem;
    }
    .source-preview {
        font-family: monospace;
        font-size: 0.7rem;
        color: #475569;
        line-height: 1.4;
    }
    /* Backend pill */
    .backend-pill {
        display: inline-flex;
        align-items: center;
        background: #f1f5f9;
        padding: 0.2rem 0.7rem;
        border-radius: 2rem;
        font-size: 0.7rem;
        font-weight: 500;
        margin: 0.5rem 0;
    }
    .backend-pill.csv {
        background: #e0f2fe;
        color: #0369a1;
    }
    .backend-pill.rag {
        background: #e0e7ff;
        color: #3730a3;
    }
    /* File chips */
    .file-chip {
        display: inline-flex;
        align-items: center;
        background: #f1f5f9;
        padding: 0.2rem 0.6rem;
        border-radius: 1rem;
        font-size: 0.7rem;
        margin: 0.2rem;
    }
    .file-chip.pdf {
        border-left: 2px solid #ef4444;
    }
    .file-chip.csv {
        border-left: 2px solid #10b981;
    }
    /* Botones */
    .stButton > button {
        background: white;
        border: 1px solid #cbd5e1;
        border-radius: 0.5rem;
        font-weight: 500;
        transition: 0.1s;
    }
    .stButton > button:hover {
        background: #f8fafc;
        border-color: #94a3b8;
    }
    .stButton > button[kind="primary"] {
        background: #3b82f6;
        border-color: #3b82f6;
        color: white;
    }
    .stButton > button[kind="primary"]:hover {
        background: #2563eb;
    }
    /* Input */
    .stTextInput > div > div > input {
        border-radius: 0.75rem;
        border: 1px solid #cbd5e1;
        padding: 0.5rem 1rem;
    }
    .stTextInput > div > div > input:focus {
        border-color: #3b82f6;
        box-shadow: 0 0 0 2px rgba(59,130,246,0.2);
    }
    /* Separadores */
    hr {
        margin: 1rem 0;
        border-color: #e2e8f0;
    }
    /* Expander */
    .streamlit-expanderHeader {
        font-size: 0.8rem;
        font-weight: 500;
        color: #475569;
    }
</style>
""", unsafe_allow_html=True)

# --- Inicialización de estado ---
def get_extended_defaults():
    base = get_session_defaults()
    base["csv_agent"] = None
    return base

def init_session_state():
    for key, value in get_extended_defaults().items():
        if key not in st.session_state:
            st.session_state[key] = value

init_session_state()

# --- Sidebar (configuración) ---
with st.sidebar:
    st.markdown("### Configuración")

    # Modelo Ollama
    st.markdown('<div class="sidebar-section-title">Modelo</div>', unsafe_allow_html=True)
    custom_model = st.text_input(
        "Nombre personalizado",
        placeholder="llama3, mistral, gemma2...",
        label_visibility="collapsed",
    )
    selected_model = st.selectbox("Predefinidos", DEFAULT_MODELS, label_visibility="collapsed")
    active_model = custom_model.strip() if custom_model.strip() else selected_model
    st.session_state.selected_model = active_model
    st.caption(f"Activo: `{active_model}`")

    st.markdown("---")

    # Parámetro top-k (solo para PDF)
    st.markdown('<div class="sidebar-section-title">Búsqueda en PDF</div>', unsafe_allow_html=True)
    top_k = st.slider(
        "Fragmentos (top-k)",
        min_value=1, max_value=15, value=4,
        help="Número de fragmentos de PDF recuperados. Los CSVs se analizan completos sin límite.",
        label_visibility="collapsed",
    )
    st.caption("CSVs: análisis completo sin límite de filas")

    st.markdown("---")

    # Subida de documentos
    st.markdown('<div class="sidebar-section-title">Documentos</div>', unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
        "PDF o CSV",
        type=["pdf", "csv"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if uploaded_files:
        if st.button("Procesar documentos", use_container_width=True, type="primary"):
            new_files = [f for f in uploaded_files if f.name not in st.session_state.processed_files]
            if not new_files:
                st.info("Todos los archivos ya están indexados.")
            else:
                pdf_chunks = []
                has_new_csv = False
                progress = st.progress(0)
                status = st.empty()

                for i, file in enumerate(new_files):
                    if not is_valid_file(file.name):
                        st.warning(f"Tipo no soportado: {file.name}")
                        continue

                    status.text(f"Cargando {file.name}...")
                    try:
                        documents, df = load_document(file)
                        if documents is not None:
                            chunks = split_documents(documents)
                            pdf_chunks.extend(chunks)
                        else:
                            has_new_csv = True
                            rows, cols = df.shape
                            st.success(f"CSV cargado: {file.name} ({rows:,} filas, {cols} columnas)")

                        st.session_state.processed_files.append(file.name)
                    except Exception as exc:
                        st.error(f"Error en {file.name}: {exc}")
                    progress.progress((i + 1) / len(new_files))

                # Indexar PDFs
                if pdf_chunks:
                    status.text("Generando embeddings para PDFs...")
                    try:
                        embeddings = get_embeddings(active_model)
                        st.session_state.vectorstore = add_to_vectorstore(
                            st.session_state.vectorstore, pdf_chunks, embeddings
                        )
                        save_vectorstore(st.session_state.vectorstore)
                        st.session_state.rag_chain = build_rag_chain(
                            st.session_state.vectorstore, active_model, top_k=top_k
                        )
                        st.success(f"PDFs indexados: {len(pdf_chunks)} fragmentos")
                    except Exception as exc:
                        st.error(f"Error en embeddings: {exc}")

                # Construir agente CSV
                if has_new_csv or (has_csv_data() and st.session_state.csv_agent is None):
                    status.text("Construyendo agente CSV...")
                    try:
                        st.session_state.csv_agent = build_csv_agent(active_model)
                        registry = get_csv_registry()
                        total_rows = sum(df.shape[0] for df in registry.values())
                        st.success(f"Agente CSV listo: {total_rows:,} filas totales")
                    except Exception as exc:
                        st.error(f"Error en agente CSV: {exc}")

                status.empty()
                progress.empty()

    st.markdown("---")

    # Cargar índice FAISS guardado
    if st.session_state.vectorstore is None:
        if st.button("Cargar índice guardado", use_container_width=True):
            try:
                embeddings = get_embeddings(active_model)
                vs = load_vectorstore(embeddings)
                if vs:
                    st.session_state.vectorstore = vs
                    st.session_state.rag_chain = build_rag_chain(vs, active_model, top_k=top_k)
                    st.success("Índice PDF cargado correctamente.")
                else:
                    st.warning("No hay índice guardado. Sube PDFs primero.")
            except Exception as exc:
                st.error(f"Error: {exc}")

    # Limpiar sesión
    if st.button("Limpiar sesión", use_container_width=True):
        clear_csv_registry()
        for key, val in get_extended_defaults().items():
            st.session_state[key] = val
        st.rerun()

    st.markdown("---")

    # Lista de archivos cargados
    st.markdown("### Archivos cargados")
    if st.session_state.processed_files:
        for fname in st.session_state.processed_files:
            ext = "csv" if is_csv_file(fname) else "pdf"
            icon = "[CSV]" if ext == "csv" else "[PDF]"
            st.markdown(f'<div class="file-chip {ext}">{icon} {fname}</div>', unsafe_allow_html=True)
        registry = get_csv_registry()
        if registry:
            st.markdown("**Datos CSV en memoria:**")
            for fname, df in registry.items():
                st.caption(f"{fname}: {df.shape[0]:,} filas · {df.shape[1]} columnas")
    else:
        st.caption("Ningún archivo cargado aún.")

# --- Área principal ---
st.markdown("""
<div class="main-header">
    <div class="badge-light">RAG · LLM · Local</div>
    <h1>Document Intelligence Assistant</h1>
    <p>PDFs → búsqueda semántica con RAG &nbsp;|&nbsp; CSVs → análisis completo con agente pandas (sin límite de filas)</p>
</div>
""", unsafe_allow_html=True)

# Métricas
registry = get_csv_registry()
total_csv_rows = sum(df.shape[0] for df in registry.values())
pdf_count = sum(1 for f in st.session_state.processed_files if is_pdf_file(f))
csv_count = sum(1 for f in st.session_state.processed_files if is_csv_file(f))

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{pdf_count}</div>
        <div class="metric-label">PDFs indexados</div>
    </div>""", unsafe_allow_html=True)
with col2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{csv_count}</div>
        <div class="metric-label">CSVs cargados</div>
    </div>""", unsafe_allow_html=True)
with col3:
    row_label = f"{total_csv_rows:,}" if total_csv_rows else "0"
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value" style="font-size:1.3rem">{row_label}</div>
        <div class="metric-label">Filas CSV totales</div>
    </div>""", unsafe_allow_html=True)
with col4:
    model_short = active_model.split(":")[0]
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value" style="font-size:1.2rem">{model_short}</div>
        <div class="metric-label">Modelo activo</div>
    </div>""", unsafe_allow_html=True)

st.markdown("---")

# Historial de conversación
if st.session_state.chat_history:
    st.markdown("### Conversación")
    for msg in st.session_state.chat_history:
        role = msg["role"]
        avatar_text = "U" if role == "user" else "A"
        bubble_class = "user" if role == "user" else "assistant"
        st.markdown(f"""
        <div class="chat-message {bubble_class}">
            <div class="chat-avatar">{avatar_text}</div>
            <div class="chat-bubble">{msg["content"]}</div>
        </div>
        """, unsafe_allow_html=True)

# Pregunta
st.markdown("### Hacer una pregunta")

no_backend = (st.session_state.rag_chain is None and st.session_state.csv_agent is None)
if no_backend:
    st.info("Sube archivos PDF o CSV en el panel izquierdo y haz clic en 'Procesar documentos'.")

with st.form(key="question_form", clear_on_submit=True):
    question = st.text_input(
        "Pregunta",
        placeholder="Ejemplo: ¿Cuál fue el total de ventas en el último trimestre? / Resume las cláusulas del contrato...",
        label_visibility="collapsed",
        disabled=no_backend,
    )
    submit = st.form_submit_button("Enviar", use_container_width=False, disabled=no_backend, type="primary")

if submit and question:
    if not is_valid_question(question):
        st.warning("Por favor, escribe una pregunta más detallada (mínimo 3 caracteres).")
    else:
        # Guardar mensaje del usuario
        st.session_state.chat_history = append_chat_message(st.session_state.chat_history, "user", question)

        with st.spinner("Analizando..."):
            try:
                answer, source_docs, backend = query_hybrid(
                    question=question,
                    rag_chain=st.session_state.rag_chain,
                    csv_agent=st.session_state.csv_agent,
                    llm_model=active_model,
                )
            except Exception as exc:
                answer = f"Error: {exc}"
                source_docs = []
                backend = "error"

        st.session_state.chat_history = append_chat_message(st.session_state.chat_history, "assistant", answer)

        # Mostrar respuesta
        if backend == "csv":
            st.markdown('<div class="backend-pill csv">Agente CSV — análisis completo del dataset</div>', unsafe_allow_html=True)
        elif backend == "rag":
            st.markdown('<div class="backend-pill rag">RAG — búsqueda semántica en PDFs</div>', unsafe_allow_html=True)

        # Burbuja de respuesta
        st.markdown(f"""
        <div class="chat-message assistant">
            <div class="chat-avatar">A</div>
            <div class="chat-bubble">{answer}</div>
        </div>
        """, unsafe_allow_html=True)

        # Fuentes
        if source_docs:
            formatted = format_source_documents(source_docs)
            label = "Dataset analizado" if backend == "csv" else f"Fuentes ({len(formatted)} fragmentos)"
            with st.expander(label, expanded=(backend == "csv")):
                for i, src in enumerate(formatted, 1):
                    page_label = get_page_label(src.get("page"))
                    page_str = f" · {page_label}" if page_label else ""
                    st.markdown(f"""
                    <div class="source-card">
                        <div class="source-title">[{i}] {src['source']}{page_str}</div>
                        <div class="source-preview">{src['preview']}</div>
                    </div>
                    """, unsafe_allow_html=True)

        st.rerun()

# Estado vacío (sin documentos ni conversación)
if not st.session_state.processed_files and not st.session_state.chat_history:
    st.markdown("---")
    st.markdown("""
    <div style="text-align:center;padding:2rem 1rem;color:#64748b;">
        <div style="font-size:2rem;margin-bottom:0.5rem;">📄📊</div>
        <div style="font-weight:500;">Ningún documento cargado</div>
        <div style="font-size:0.85rem;">Sube PDFs para búsqueda semántica o CSVs para análisis con IA</div>
    </div>
    """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#94a3b8;font-size:0.7rem;'>LangChain · FAISS · Ollama · Streamlit · Pandas DataFrame Agent</div>",
    unsafe_allow_html=True,
)