# Dummy Fraud Control

App de demostración que estima la probabilidad de fraude de un carrito de compra.
Proyecto académico con datos ficticios de [DummyJSON](https://dummyjson.com). La etiqueta de fraude es simulada.

## Cómo abrirla

Necesitas Python 3.13 e internet para instalar las librerías la primera vez.
Abre una terminal dentro de esta carpeta y ejecuta los comandos uno a uno.

**Windows**

    py -3.13 -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt
    .venv\Scripts\python -m streamlit run app.py --server.port 8501

**Mac o Linux**

    python3.13 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/python -m streamlit run app.py --server.port 8501

Después abre http://localhost:8501 en el navegador. Para pararla, pulsa Ctrl + C.
