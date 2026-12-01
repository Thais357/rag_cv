# Agente RAG con LangGraph (documentos + búsqueda web)

Asistente de portafolio que responde preguntas sobre mi perfil usando mis documentos (RAG). Si la base vectorial no tiene información relevante, busca en internet, y si tampoco hay resultados, devuelve un mensaje por defecto. Corre en local con modelos de Ollama.

> **English summary:** Portfolio assistant that answers questions about my profile using my own documents (RAG). If the vector store has nothing relevant it falls back to a web search, and if that also fails it returns a default message instead of making something up. The routing is decided by a fixed LangGraph graph, not by the LLM. Runs fully locally with Ollama (Python, LangGraph, LangChain).

## Demo

Ejemplo de flujo en consola para los tres caminos del grafo (`vectordb`, `web_search` y `fallback`):

```text
Tú: ¿Qué hace Thais en Tanren Tech?
0.705 | Especialista en Mantenimiento Web e infraestructura (Freelance) Tanren
SOURCE: vectordb
Asistente: En Tanren Tech 2024, Thais Alonso Tarafa trabaja como freelance, realizando mantenimiento a sitios web WordPress y Drupal alojados en Pantheon.

Tú: ¿Qué es Pantheon Terminus?
0.440 | ... (por debajo de THRESHOLD = 0.5 → pasa a web_search)
SOURCE: web
Asistente: Terminus es la herramienta CLI oficial de Pantheon para gestionar sitios, despliegues y entornos desde la terminal [https://docs.pantheon.io/terminus].

Tú: ¿Cuánto mide el monte Everest?
0.463 | Especialista en Mantenimiento Web e infraestructura (Freelance) Tanren
Error en la búsqueda web: No results found.
# Sin resultados en vectordb ni en web → nodo fallback (sin llamar al LLM)
```

## Flujo del agente

```mermaid
flowchart TD
    A[START] --> B[retrieve]
    B -->|hay resultados| E[generate]
    B -->|vacío| C[web_search]
    C -->|hay resultados| E
    C -->|nada| D[fallback]
    E --> F[END]
    D --> F
```

| Nodo | Qué hace |
|---|---|
| `retrieve_from_vectorstore` | Busca en la base vectorial y se queda con los fragmentos que superan un umbral de similitud |
| `web_search` | Busca en internet (DuckDuckGo) cuando el RAG no trae nada |
| `generate` | El LLM responde usando el contexto recuperado y cita la fuente |
| `fallback` | Mensaje por defecto, sin llamar al LLM |

La decisión de consultar **siempre primero** la base vectorial la toma el grafo (nodos fijos y rutas condicionales), no el LLM.

## Stack

- **LangGraph** y **LangChain** para el grafo y las integraciones
- **Ollama** para correr modelos en local (chat y embeddings)
- **InMemoryVectorStore** como base vectorial
- **ddgs** (DuckDuckGo) para la búsqueda web
- **Python 3.12**

## Estructura

```
.
├─ ingest.py                 # carga documentos (.md), chunking, embeddings y vector store
├─ grap.py                   # estado, nodos, rutas condicionales y grafo de LangGraph
├─ data/                     # documentos del perfil a indexar (info.md)
├─ bitacora de errores.md    # bitácora de errores y aprendizajes
├─ api.py                    # reservado para futura API con FastAPI
└─ requirements.txt
```

## Cómo ejecutarlo

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

ollama pull llama3.2:3b
ollama pull mxbai-embed-large

python grap.py
```

## Ejemplos

| Pregunta | Fuente | Respuesta |
|---|---|---|
| ¿Qué hace Thais en Tanren Tech? | `vectordb` | En Tanren Tech 2024, Thais Alonso Tarafa trabaja como freelance, realizando mantenimiento a sitios web WordPress y Drupal alojados en Pantheon. |
| ¿Qué es Pantheon Terminus? | `web` | Si la similitud con los documentos no supera el umbral (`0.5`), el grafo consulta DuckDuckGo (`ddgs`) y `generate` responde usando los resultados web citando la URL entre corchetes. |
| ¿Cuánto mide el monte Everest? (sin resultados web / error de red) | `fallback` | No supera el umbral en `vectordb` (`0.463`) y, si `web_search` no devuelve resultados o falla, el grafo enruta a `fallback` para devolver el mensaje por defecto sin invocar al LLM. |

## Evaluación

El umbral de similitud (`THRESHOLD`) se evaluó comparando la similitud coseno de `InMemoryVectorStore` (`mxbai-embed-large`) entre preguntas propias (cuya respuesta está en `data/info.md`) y preguntas ajenas:

- **Preguntas propias probadas:** 6 (scores entre `0.593` y `0.802`, ej. *"¿Qué proyecto destacado hizo en Fiverr en 2025?"* → `0.802`, *"¿Qué hace Thais en Tanren Tech?"* → `0.705`, *"¿Qué idiomas habla Thais?"* → `0.593`).
- **Preguntas ajenas probadas:** 6 (scores entre `0.463` y `0.642`, ej. *"¿Cuánto mide el monte Everest?"* → `0.463`, *"¿Cuál es la capital de Japón?"* → `0.627`).
- **Umbral actual en código:** `0.5`
- **Resultado:** con `0.5`, **6/6** preguntas propias recuperaron contexto desde `vectordb` (100% de recall), mientras que **1/6** preguntas ajenas bajó del umbral hacia `web_search`/`fallback` y **5/6** pasaron el filtro (aunque el prompt indica al modelo responder que el dato no aparece en el CV). Como siguiente ajuste, subir el umbral a ~`0.65` mejoraría la separación entre ambos grupos (5/6 propias en `vectordb` y 6/6 ajenas derivadas a búsqueda web).

## Decisiones de diseño

- **Nodos fijos y rutas condicionales en lugar de un agente ReAct:** quería consultar siempre primero la base vectorial, y en un agente ReAct es el LLM quien elige las herramientas.
- **Fallback sin llamar al LLM:** si no hay contexto, devuelve un mensaje por defecto y no hay riesgo de que el modelo invente.
- **InMemoryVectorStore:** el corpus actual es pequeño (un documento Markdown estructurado dividido en 5 chunks), así que un índice en memoria evita infraestructura adicional y agiliza las pruebas locales; persistir el índice en disco queda como mejora pendiente.
- **Tamaño de chunk y solape (`chunk_size=1000`, `chunk_overlap=50`):** con chunks más pequeños las secciones del perfil se cortaban a la mitad y el modelo decía que no había información aunque el dato existiera. Con `1000` caracteres cada experiencia o sección cabe en un bloque completo y el solape de `50` conserva continuidad entre fragmentos.
- **llama3.2:3b y mxbai-embed-large:** elegidos para ejecutar el asistente 100% en local con Ollama sin costes de API. Modelos más grandes (como `qwen2.5:7b`) superaban la memoria RAM disponible (~4.2 GiB en el equipo de desarrollo), mientras que `llama3.2:3b` (2.0 GB) junto a `mxbai-embed-large` (669 MB) corren de forma estable en local.

## Limitaciones y pendientes

- La búsqueda web puede devolver **homónimos** (otra persona con el mismo nombre), así que en preguntas sobre mi perfil puede dar información de alguien más.
- Los embeddings funcionan peor con nombres propios que con significado.
- Un modelo de 3B a veces responde en inglés o ignora instrucciones.

- [ ] Búsqueda híbrida (BM25 + vectores) para nombres propios
- [ ] Reescribir preguntas de seguimiento usando el historial
- [ ] Persistir el índice en disco
- [ ] Decidir si la búsqueda web aplica a preguntas sobre mi perfil
- [ ] API con FastAPI y límites de uso
- [ ] Dockerfile y pruebas del enrutamiento del grafo

## Bitácora de aprendizaje

Además del código, llevé un registro de los errores que tuve y cómo los resolví: [bitacora de errores.md](bitacora%20de%20errores.md).
