"""
Dummy Fraud Control · Detector de fraude en carritos de compra
App de demostración del proyecto de IA aplicada a la Ciberseguridad (EUNEIZ).

Ejecutar con:  streamlit run app.py
(El tema pastel está en .streamlit/config.toml)
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import requests
import streamlit as st

from fraude_utils import CATEGORIAS_RIESGO, calcular_features, puntos_riesgo

BASE = Path(__file__).parent

# ---------------------------------------------------------------- paleta pastel
TEXTO, TEXTO_SUAVE = "#4B4458", "#8C819E"
LAVANDA, LAVANDA_OSC = "#C9B8F5", "#9A7BE0"
ROSA, MELOCOTON, MENTA, CIELO, MANTEQUILLA = "#F7A9C4", "#FFC89A", "#8FD5B6", "#9CC9F5", "#F6DE8D"

# nivel de riesgo -> (color fuerte, fondo pastel, texto)
NIVELES = {
    "BAJO": ("#7FCFAB", "#E3F7EE", "#3E8A69"),
    "MEDIO": ("#F2B077", "#FFF0E0", "#B0703A"),
    "ALTO": ("#E8829A", "#FFE6EC", "#B8516B"),
}

st.set_page_config(page_title="Dummy Fraud Control · Detector de fraude", page_icon="🌷", layout="wide")

# Plantilla de Plotly a juego con el tema
pio.templates["pastel"] = go.layout.Template(layout=go.Layout(
    separators=",.",  # decimales con coma y miles con punto, como en español
    font=dict(family="Nunito, sans-serif", color=TEXTO, size=13),
    title=dict(font=dict(family="Quicksand, sans-serif", size=16, color=TEXTO)),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    colorway=[LAVANDA, ROSA, MENTA, MELOCOTON, CIELO, MANTEQUILLA],
    xaxis=dict(gridcolor="#F0E8F7", zerolinecolor="#EADFF7", linecolor="#EADFF7"),
    yaxis=dict(gridcolor="#F0E8F7", zerolinecolor="#EADFF7", linecolor="#EADFF7"),
    legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=-0.2, x=0.5, xanchor="center", yanchor="top", title_text=""),
    hoverlabel=dict(bgcolor="white", bordercolor=LAVANDA, font=dict(family="Nunito", color=TEXTO)),
    margin=dict(t=50, b=30, l=10, r=10),
))
pio.templates.default = "pastel"

st.markdown(f"""
<style>
/* Fondo con un degradado muy suave */
.stApp {{
    background:
        radial-gradient(circle at 8% 0%, #FDE8F1 0, transparent 35%),
        radial-gradient(circle at 95% 10%, #E9E2FF 0, transparent 35%),
        radial-gradient(circle at 50% 100%, #E2F6EE 0, transparent 40%),
        #FFF9F7;
}}
header[data-testid="stHeader"] {{ background: transparent; }}

/* Títulos con degradado */
.stApp h1 {{
    background: linear-gradient(90deg, #9A7BE0 0%, #E58FB0 55%, #F2A97A 100%);
    -webkit-background-clip: text; background-clip: text; color: transparent !important;
    letter-spacing: -0.5px;
}}
.icono-pagina {{
    width: 58px; height: 58px; border-radius: 20px; display: flex; align-items: center; justify-content: center;
    font-size: 30px; background: linear-gradient(135deg, #EDE4FF, #FFE3EE 60%, #FFEBD9);
    box-shadow: 0 6px 18px rgba(169,139,234,0.18); margin-bottom: -4px;
}}
.subtitulo {{ color: {TEXTO_SUAVE}; font-size: 1.05rem; margin: -0.6rem 0 1.4rem 0; }}

/* Tarjetas de métricas */
div[data-testid="stMetric"] {{
    background: rgba(255,255,255,0.85);
    border: 1px solid #F0E6FA; border-radius: 20px;
    padding: 14px 18px; box-shadow: 0 6px 20px rgba(169,139,234,0.10);
}}
div[data-testid="stMetricLabel"] p {{ color: {TEXTO_SUAVE}; font-weight: 600; }}

/* Botones tipo píldora */
.stButton > button {{
    background: white; border: 1px solid #E6DAF8; color: {TEXTO};
    box-shadow: 0 3px 10px rgba(169,139,234,0.10); transition: all .15s ease;
}}
.stButton > button:hover {{
    background: linear-gradient(90deg, #F1EAFF, #FFE9F1); border-color: {LAVANDA};
    color: #7356BF; transform: translateY(-1px);
}}

/* Gráficos y tablas dentro de tarjetas */
div[data-testid="stPlotlyChart"], div[data-testid="stDataFrame"], div[data-testid="stDataEditor"] {{
    background: rgba(255,255,255,0.85); border-radius: 20px; padding: 8px;
    box-shadow: 0 6px 20px rgba(169,139,234,0.10);
}}
div[data-testid="stExpander"] details {{ background: rgba(255,255,255,0.7); border-radius: 16px; }}
hr {{ border-color: #F0E6FA !important; }}

/* Componentes propios */
.tarjeta {{
    background: rgba(255,255,255,0.88); border: 1px solid #F0E6FA; border-radius: 24px;
    padding: 20px 24px; box-shadow: 0 8px 24px rgba(169,139,234,0.12); margin-bottom: 14px;
}}
.tarjeta-riesgo {{ border-radius: 24px; padding: 22px 26px; margin-bottom: 14px; }}
.tarjeta-riesgo .etiqueta {{ font-size: .85rem; font-weight: 700; letter-spacing: 1.5px; opacity: .75; }}
.tarjeta-riesgo .nivel {{ font-family: Quicksand, sans-serif; font-size: 2.3rem; font-weight: 700; line-height: 1.1; }}
.tarjeta-riesgo .accion {{ font-size: 1.05rem; font-weight: 600; margin-top: 6px; }}
.tarjeta-riesgo .nota {{ font-size: .85rem; opacity: .75; margin-top: 8px; }}
.chip {{
    display: inline-block; padding: 7px 14px; border-radius: 999px; margin: 4px 6px 4px 0;
    font-size: .92rem; font-weight: 600;
}}
.chip-bloque {{ display: block; border-radius: 14px; padding: 10px 14px; margin: 8px 0; line-height: 1.35; }}
.chip-riesgo {{ background: #FFE6EC; color: #B8516B; }}
.chip-ok {{ background: #E3F7EE; color: #3E8A69; }}
.chip-info {{ background: #F1EAFF; color: #7356BF; }}
.marca-ceja {{ font-family: Quicksand, sans-serif; font-size: .8rem; font-weight: 700; letter-spacing: 4px;
               color: #E58FB0; margin-bottom: -2px; }}
.marca {{ font-family: Quicksand, sans-serif; font-size: 1.6rem; font-weight: 700; line-height: 1.15;
          background: linear-gradient(90deg, #9A7BE0, #E58FB0); -webkit-background-clip: text;
          background-clip: text; color: transparent; }}
.marca-sub {{ color: {TEXTO_SUAVE}; font-size: .9rem; margin-bottom: .5rem; }}
.mini-kpi {{ background: white; border-radius: 16px; padding: 10px 14px; margin: 6px 0;
             border: 1px solid #EADFF7; font-size: .9rem; }}
.mini-kpi b {{ color: #7356BF; }}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- carga de recursos
@st.cache_resource
def cargar_modelos():
    modelo = joblib.load(BASE / "modelo" / "modelo_fraude.joblib")
    iso = joblib.load(BASE / "modelo" / "isolation_forest.joblib")
    meta = json.loads((BASE / "modelo" / "metadatos.json").read_text(encoding="utf-8"))
    return modelo, iso, meta


@st.cache_data
def cargar_datos():
    productos = json.loads((BASE / "data" / "productos.json").read_text(encoding="utf-8"))["products"]
    catalogo = pd.DataFrame(productos)
    dataset = pd.read_csv(BASE / "data" / "dataset_carritos.csv")
    return catalogo, dataset


try:
    modelo, iso, meta = cargar_modelos()
    catalogo, dataset = cargar_datos()
except FileNotFoundError:
    st.error("No se encuentra el modelo. Ejecuta primero el notebook `proyecto_fraude_carritos.ipynb`.")
    st.stop()

FEATURES, UMBRAL = meta["features"], meta["umbral"]
categoria_por_id = dict(zip(catalogo["id"], catalogo["category"]))
producto_por_titulo = catalogo.drop_duplicates("title").set_index("title")
normales = dataset[dataset["is_suspicious"] == 0]


# ---------------------------------------------------------------- utilidades
def cabecera(emoji, titulo, subtitulo):
    """Cabecera de página: icono en un círculo pastel + título con degradado + subtítulo."""
    st.markdown(f"<div class='icono-pagina'>{emoji}</div>", unsafe_allow_html=True)
    st.title(titulo)
    st.markdown(f"<div class='subtitulo'>{subtitulo}</div>", unsafe_allow_html=True)


def num(x, dec=2):
    """Número en formato español: 1.234,56"""
    return f"{x:,.{dec}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def euros(x, dec=2):
    return f"{num(x, dec)} €"


def pct(x, dec=1):
    """Proporción (0-1) como porcentaje en formato español: 12,3 %"""
    return f"{num(x * 100, dec)} %"


def analizar(productos):
    """Devuelve features, probabilidad del modelo, si es anómalo y reglas activadas."""
    f = calcular_features(productos, categoria_por_id)
    X = pd.DataFrame([f])[FEATURES]
    prob = float(modelo.predict_proba(X)[0, 1])
    anomalo = bool(iso.predict(X)[0] == -1)
    puntos, reglas = puntos_riesgo(f)
    return f, prob, anomalo, puntos, reglas


def nivel_riesgo(prob):
    if prob >= max(0.6, UMBRAL):
        return "ALTO", "🚨 Bloquear y revisar manualmente"
    if prob >= UMBRAL:
        return "MEDIO", "🔎 Enviar a revisión / pedir verificación 3-D Secure"
    return "BAJO", "🌿 Aprobar la transacción"


def gauge(prob, nivel):
    fuerte = NIVELES[nivel][0]
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob * 100,
        number={"suffix": " %", "font": {"size": 34, "family": "Quicksand", "color": NIVELES[nivel][2]}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#D9CCEE", "tickfont": {"color": TEXTO_SUAVE}},
            "bar": {"color": fuerte, "thickness": 0.32},
            "bgcolor": "white",
            "borderwidth": 0,
            "steps": [
                {"range": [0, UMBRAL * 100], "color": "#E3F7EE"},
                {"range": [UMBRAL * 100, max(60, UMBRAL * 100)], "color": "#FFF0E0"},
                {"range": [max(60, UMBRAL * 100), 100], "color": "#FFE6EC"},
            ],
            "threshold": {"line": {"color": LAVANDA_OSC, "width": 3}, "thickness": 0.9, "value": UMBRAL * 100},
        },
        title={"text": "Probabilidad de fraude", "font": {"size": 15, "color": TEXTO_SUAVE}},
    ))
    fig.update_layout(height=270, margin=dict(t=50, b=20, l=45, r=45))
    return fig


def tarjeta_riesgo(nivel, accion):
    fuerte, fondo, texto = NIVELES[nivel]
    st.markdown(f"""
<div class="tarjeta-riesgo" style="background:{fondo}; color:{texto}; border:2px solid {fuerte}55;">
  <div class="etiqueta">NIVEL DE RIESGO</div>
  <div class="nivel">Riesgo <span style='color:{texto}'>{nivel}</span></div>
  <div class="accion">{accion}</div>
  <div class="nota">Umbral de alerta del modelo: {pct(UMBRAL, 0)} · elegido para priorizar la detección de fraudes</div>
</div>""", unsafe_allow_html=True)


def mostrar_resultado(productos):
    f, prob, anomalo, puntos, reglas = analizar(productos)
    nivel, accion = nivel_riesgo(prob)

    c1, c2 = st.columns([1, 1.3], gap="large")
    with c1:
        st.plotly_chart(gauge(prob, nivel), width="stretch")
    with c2:
        tarjeta_riesgo(nivel, accion)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("💶 Importe", euros(f["total"], 0))
    m2.metric("📦 Unidades", f["totalQuantity"])
    m3.metric("🏷️ Descuento", pct(f["discount_ratio"]))
    m4.metric("⚠️ Uds. alto riesgo", f["risk_units"])

    if anomalo:
        st.warning("🔍 El detector de anomalías (Isolation Forest) también considera este carrito **atípico**.")
    else:
        st.info("🔍 El detector de anomalías (Isolation Forest) lo considera un carrito **típico**.")

    st.markdown("#### ¿Por qué? 💭")
    e1, e2 = st.columns(2, gap="large")
    with e1:
        chips = "".join(f"<span class='chip chip-bloque chip-riesgo'>● {desc} · <b>+{f'{pts:g}'.replace('.', ',')} pts</b></span>" for _, desc, pts in reglas) \
            or "<span class='chip chip-bloque chip-ok'>● Ninguna regla de riesgo activada</span>"
        st.markdown(f"""
<div class="tarjeta">
  <b>Señales de riesgo detectadas</b>{chips}
  <p style="color:{TEXTO_SUAVE}; font-size:.85rem; margin-top:14px;">
  Las reglas sirven para explicar el resultado; la predicción la hace el modelo de ML,
  que ha aprendido de los ejemplos y combina todas las variables.</p>
</div>""", unsafe_allow_html=True)
    with e2:
        st.markdown("**Comparación con un carrito normal típico**")
        comp = pd.DataFrame({
            "Variable": ["Importe", "Precio medio", "Unidades", "Uds. alto riesgo", "Descuento"],
            "Este carrito": [euros(f["total"]), euros(f["avg_item_price"]), num(f["totalQuantity"], 0),
                             num(f["risk_units"], 0), pct(f["discount_ratio"])],
            "Mediana normal": [euros(normales["total"].median()), euros(normales["avg_item_price"].median()),
                               num(normales["totalQuantity"].median(), 0), num(normales["risk_units"].median(), 0),
                               pct(normales["discount_ratio"].median())],
        })
        st.dataframe(comp, hide_index=True, width="stretch")

    if puntos >= 3.5 and prob < UMBRAL:
        st.error("🧪 **El modelo y las reglas no coinciden.** Las reglas indican mucho riesgo, pero el modelo no. "
                 "Este carrito es distinto a los que el modelo vio al entrenar (por ejemplo, muy caro pero sin "
                 "productos de categorías de riesgo) y no sabe generalizar a él. En un sistema real se enviaría "
                 "a revisión manual y se usaría para reentrenar el modelo.")
    elif puntos == 0 and prob >= UMBRAL:
        st.warning("🧪 El modelo da alerta aunque no se activa ninguna regla: ha detectado un patrón combinado "
                   "que las reglas simples no recogen.")

    with st.expander("Ver todas las variables que recibe el modelo"):
        st.dataframe(pd.DataFrame([f])[FEATURES], hide_index=True, width="stretch")


# ---------------------------------------------------------------- carritos de ejemplo
def linea(titulo, cantidad, descuento=None):
    p = producto_por_titulo.loc[titulo]
    return {"Producto": titulo, "Cantidad": cantidad,
            "Descuento %": float(p["discountPercentage"] if descuento is None else descuento)}


EJEMPLOS = {
    "🧺 Compra normal": [linea("Apple", 3), linea("Eggs", 2), linea("Blue Frock", 1)],
    "📱 Reventa de móviles": [linea("iPhone 13 Pro", 4), linea("Samsung Galaxy S10", 3), linea("Apple iPhone Charger", 4)],
    "🏍️ Alto valor": [linea("Generic Motorcycle", 1), linea("Rolex Submariner Watch", 1)],
    "🎟️ Abuso de cupones": [linea("Apple Airpods", 5, 19), linea("Pampi Shoes", 4, 18), linea("Metal Baseball Bat", 3, 19)],
    "🧪 Caso fuera de distribución": [linea("Annibale Colombo Bed", 1, 19),
                                      linea("Knoll Saarinen Executive Conference Chair", 5, 18),
                                      linea("Wooden Bathroom Sink With Mirror", 5, 19),
                                      linea("Bedside Table African Cherry", 3, 17)],
}


# ---------------------------------------------------------------- barra lateral
st.sidebar.markdown("<div class='marca-ceja'>🌷 DUMMY</div><div class='marca'>Fraud Control</div>"
                    "<div class='marca-sub'>Detección de fraude en e-commerce con Machine Learning</div>",
                    unsafe_allow_html=True)
pagina = st.sidebar.radio(
    "Navegación",
    ["🛒 Analizar carrito", "🌐 Carrito en vivo (API)", "📊 Panel de carritos", "🧠 Sobre el modelo"],
)
st.sidebar.divider()
st.sidebar.markdown(f"""
<div class='mini-kpi'>🤖 Modelo · <b>{meta['modelo']}</b></div>
<div class='mini-kpi'>📈 ROC-AUC en test · <b>{num(meta['test_roc_auc'], 3)}</b></div>
<div class='mini-kpi'>🎯 Fraudes detectados · <b>{pct(meta['test']['Recall'], 0)}</b></div>
""", unsafe_allow_html=True)
st.sidebar.caption("Proyecto · IA aplicada a la Ciberseguridad · EUNEIZ\n\nDatos: dummyjson.com")


# ---------------------------------------------------------------- páginas
if pagina == "🛒 Analizar carrito":
    cabecera("🛒", "Analizar un carrito",
             "Construye un carrito con productos del catálogo de DummyJSON (o carga un ejemplo) "
             "y el modelo estimará la probabilidad de que sea <b>fraudulento</b> ✨")

    if "carrito" not in st.session_state:
        st.session_state.carrito = pd.DataFrame(EJEMPLOS["🧺 Compra normal"])
        st.session_state.version = 0

    st.markdown("**Cargar un ejemplo:**")
    cols = st.columns(len(EJEMPLOS))
    for col, (nombre, lineas) in zip(cols, EJEMPLOS.items()):
        if col.button(nombre, width="stretch"):
            st.session_state.carrito = pd.DataFrame(lineas)
            st.session_state.version += 1

    editado = st.data_editor(
        st.session_state.carrito,
        key=f"editor_{st.session_state.version}",
        num_rows="dynamic",
        width="stretch",
        column_config={
            "Producto": st.column_config.SelectboxColumn(
                "Producto", options=sorted(catalogo["title"].unique()), required=True, width="large"),
            "Cantidad": st.column_config.NumberColumn("Cantidad", min_value=1, max_value=20, step=1, required=True),
            "Descuento %": st.column_config.NumberColumn("Descuento %", min_value=0.0, max_value=90.0, step=0.5,
                                                         format="%.1f", required=True),
        },
    )
    editado = editado.dropna()

    if editado.empty:
        st.info("Añade al menos un producto al carrito.")
    else:
        chips = "".join(
            f"<span class='chip {'chip-riesgo' if producto_por_titulo.loc[t, 'category'] in CATEGORIAS_RIESGO else 'chip-info'}'>"
            f"{t} · {producto_por_titulo.loc[t, 'category']} · {euros(producto_por_titulo.loc[t, 'price'])}</span>"
            for t in editado["Producto"])
        st.markdown(f"<div style='margin:4px 0 6px 0'>{chips}</div>"
                    f"<div style='color:{TEXTO_SUAVE}; font-size:.8rem'>En rosa: categorías de alto riesgo de reventa</div>",
                    unsafe_allow_html=True)

        productos = [{
            "id": int(producto_por_titulo.loc[r["Producto"], "id"]),
            "price": float(producto_por_titulo.loc[r["Producto"], "price"]),
            "quantity": int(r["Cantidad"]),
            "discountPercentage": float(r["Descuento %"]),
        } for _, r in editado.iterrows()]
        st.divider()
        mostrar_resultado(productos)


elif pagina == "🌐 Carrito en vivo (API)":
    cabecera("🌐", "Carrito real en vivo",
             "Descarga un carrito directamente de la API <code>dummyjson.com/carts/{id}</code> "
             "y lo analiza en tiempo real, como haría un sistema antifraude en producción.")

    c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
    st.session_state.setdefault("cart_id", 1)
    c2.button("🎲 Aleatorio", width="stretch",
              on_click=lambda: st.session_state.update(cart_id=int(np.random.randint(1, 209))))
    cart_id = int(c1.number_input("ID del carrito (1-208)", min_value=1, max_value=208, step=1, key="cart_id"))

    try:
        res = requests.get(f"https://dummyjson.com/carts/{int(cart_id)}", timeout=10)
        res.raise_for_status()
        carrito = res.json()
        st.success(f"Carrito #{carrito['id']} descargado de la API · {euros(carrito['total'])} 💌")
    except Exception as e:
        st.warning(f"No se pudo conectar con la API ({e}). Uso la copia local del carrito.")
        carritos = json.loads((BASE / "data" / "carritos.json").read_text(encoding="utf-8"))["carts"]
        carrito = next(c for c in carritos if c["id"] == cart_id)

    tabla = pd.DataFrame(carrito["products"])
    tabla["category"] = tabla["id"].map(categoria_por_id)
    fotos = st.columns(min(len(carrito["products"]), 6))
    for col, p in zip(fotos, carrito["products"]):
        with col:
            st.image(p["thumbnail"], width=90)
            st.caption(f"{p['title']} ×{p['quantity']}")
    tabla_vista = pd.DataFrame({
        "Producto": tabla["title"], "Categoría": tabla["category"], "Precio": tabla["price"].map(euros),
        "Cantidad": tabla["quantity"], "Descuento": (tabla["discountPercentage"] / 100).map(pct),
        "Total": tabla["total"].map(euros),
    })
    st.dataframe(tabla_vista, hide_index=True, width="stretch")
    st.divider()
    mostrar_resultado(carrito["products"])


elif pagina == "📊 Panel de carritos":
    cabecera("📊", "Panel de monitorización",
             "Los 208 carritos de DummyJSON puntuados por el modelo, como los vería un analista del equipo antifraude.")
    st.caption("Nota: el modelo final se entrenó con estos mismos carritos, así que aquí acierta más que con carritos "
               "nuevos. Las métricas honestas (sobre datos no vistos) están en «Sobre el modelo».")

    datos = dataset.copy()
    datos["prob_fraude"] = modelo.predict_proba(datos[FEATURES])[:, 1]
    datos["nivel"] = datos["prob_fraude"].apply(lambda p: nivel_riesgo(p)[0])
    datos["anomalia"] = iso.predict(datos[FEATURES]) == -1

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("🛍️ Carritos", len(datos))
    k2.metric("🔔 Alertas", help="Carritos con riesgo medio o alto", value=int((datos["prob_fraude"] >= UMBRAL).sum()))
    k3.metric("🚨 Riesgo alto", int((datos["nivel"] == "ALTO").sum()))
    k4.metric("💸 En alerta", help="Importe total de los carritos con alerta", value=f"{num(datos.loc[datos['prob_fraude'] >= UMBRAL, 'total'].sum() / 1e6)} M€")

    g1, g2 = st.columns(2)
    colores_nivel = {n: v[0] for n, v in NIVELES.items()}
    with g1:
        fig = px.histogram(datos, x="prob_fraude", nbins=20, color="nivel",
                           category_orders={"nivel": ["BAJO", "MEDIO", "ALTO"]},
                           color_discrete_map=colores_nivel,
                           labels={"prob_fraude": "Probabilidad de fraude", "nivel": "Riesgo"},
                           title="Distribución de la probabilidad de fraude")
        fig.update_traces(marker_line_color="white", marker_line_width=1.5)
        fig.add_vline(x=UMBRAL, line_dash="dot", line_color=LAVANDA_OSC, annotation_text="umbral",
                      annotation_font_color=LAVANDA_OSC)
        fig.update_layout(bargap=0.08, yaxis_title="Nº de carritos")
        st.plotly_chart(fig, width="stretch")
    with g2:
        fig = px.scatter(datos, x="total", y="risk_units", color="prob_fraude", size="totalQuantity",
                         log_x=True, hover_data=["cart_id"],
                         color_continuous_scale=["#8FD5B6", "#F6DE8D", "#FFC89A", "#F7A9C4", "#E8829A"],
                         labels={"total": "Importe (€, log)", "risk_units": "Uds. de alto riesgo",
                                 "prob_fraude": "P(fraude)"},
                         title="Importe vs. unidades de alto riesgo")
        fig.update_traces(marker=dict(line=dict(color="white", width=1), opacity=0.85))
        st.plotly_chart(fig, width="stretch")

    st.markdown("#### Cola de revisión 📋")
    filtro = st.multiselect("Nivel de riesgo", ["ALTO", "MEDIO", "BAJO"], default=["ALTO", "MEDIO"])
    cola = (datos[datos["nivel"].isin(filtro)]
            .sort_values("prob_fraude", ascending=False)
            [["cart_id", "prob_fraude", "nivel", "total", "totalQuantity", "discount_ratio",
              "risk_units", "anomalia"]])
    # Importes y descuentos como texto en formato español (la tabla ya va ordenada por probabilidad)
    cola["total"] = cola["total"].map(euros)
    cola["discount_ratio"] = cola["discount_ratio"].map(pct)
    st.dataframe(
        cola, hide_index=True, width="stretch",
        column_config={
            "cart_id": "Carrito",
            "prob_fraude": st.column_config.ProgressColumn("P(fraude)", min_value=0, max_value=1, format="percent",
                                                           color="#E8829A"),
            "nivel": "Riesgo", "total": "Importe",
            "totalQuantity": "Unidades",
            "discount_ratio": "Descuento",
            "risk_units": "Uds. riesgo", "anomalia": "Anómalo (IF)",
        },
    )


else:
    cabecera("🧠", "Sobre el modelo", "Cómo funciona el modelo, qué tal predice y en qué se fija.")

    st.markdown(f"""
<div class="tarjeta">
<p><b>🎯 Problema:</b> predecir si un carrito de compra es fraudulento (clasificación binaria supervisada).</p>
<p><b>📦 Datos:</b> {meta['n_carritos']} carritos y 194 productos de la API pública DummyJSON, convertidos en
{len(FEATURES)} variables de comportamiento (importe, unidades, descuentos, categorías de alto riesgo…).</p>
<p><b>🏷️ Etiqueta:</b> simulada con reglas antifraude + aleatoriedad, porque DummyJSON no incluye fraude real.
Por el ruido, ningún modelo puede superar un <b>{pct(meta['exactitud_maxima_teorica'])}</b> de exactitud.</p>
<p style="margin-bottom:0"><b>🤖 Modelo elegido:</b> {meta['modelo']}, el de mayor ROC-AUC en validación cruzada.
Umbral de alerta: <b>{pct(UMBRAL, 0)}</b>, elegido maximizando F2 (prioriza detectar fraudes).</p>
</div>""", unsafe_allow_html=True)

    t = meta["test"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Exactitud (test)", pct(t["Exactitud"]))
    k2.metric("Precisión (test)", pct(t["Precisión"]))
    k3.metric("Recall (test)", pct(t["Recall"]))
    k4.metric("ROC-AUC (test)", num(meta["test_roc_auc"], 3))

    st.markdown("#### Comparación de modelos (validación cruzada 5-fold)")
    cv = pd.DataFrame(meta["cv"]).T
    fig = px.bar(cv.reset_index().melt(id_vars="index"), x="index", y="value", color="variable", barmode="group",
                 labels={"index": "", "value": "Puntuación", "variable": "Métrica"})
    fig.update_yaxes(range=[0.5, 1])
    fig.update_traces(marker_line_color="white", marker_line_width=1.5)
    st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Matriz de confusión (test)")
        cm = np.array(meta["matriz_confusion_test"])
        fig = px.imshow(cm, text_auto=True, color_continuous_scale=["#FFFFFF", "#E7DDFB", "#B9A2F0"],
                        x=["Normal", "Sospechoso"], y=["Normal", "Sospechoso"],
                        labels={"x": "Predicción", "y": "Real", "color": "Carritos"})
        fig.update_traces(textfont=dict(size=22, family="Quicksand", color=TEXTO), xgap=4, ygap=4)
        st.plotly_chart(fig, width="stretch")
    with c2:
        st.markdown("#### Importancia de las variables")
        imp = pd.Series(meta["importancias"]).sort_values()
        fig = px.bar(imp, orientation="h", labels={"value": "Pérdida de ROC-AUC al permutar", "index": ""})
        fig.update_layout(showlegend=False)
        fig.update_traces(marker_color=ROSA, marker_line_color="white", marker_line_width=1)
        st.plotly_chart(fig, width="stretch")

    st.markdown("""
<div class="tarjeta">
<b>🌱 Limitaciones</b>
<ul style="margin-bottom:0">
<li>Etiqueta simulada: con fraude real (chargebacks) habría que reentrenar y el rendimiento sería menor.</li>
<li>Pocos datos (208 carritos) y algunos tipos de fraude con muy pocos ejemplos (abuso de descuentos).</li>
<li>Un sistema real añadiría IP, dispositivo, geolocalización, hora, historial del usuario, <i>velocity</i>…</li>
</ul>
</div>""", unsafe_allow_html=True)
