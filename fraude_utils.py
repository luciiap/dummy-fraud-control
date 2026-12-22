"""
Funciones compartidas por el notebook y la app de detección de fraude en carritos.

- calcular_features(): convierte un carrito (lista de productos) en las variables del modelo.
- puntos_riesgo():      reglas antifraude que se usan para generar la etiqueta (ground truth).
- etiquetar():          genera la etiqueta 'is_suspicious' de forma probabilística a partir de los puntos.
"""
import numpy as np
import pandas as pd

# Categorías de DummyJSON con alto valor de reventa: objetivo típico del fraude con tarjetas robadas
CATEGORIAS_RIESGO = {
    "smartphones", "laptops", "tablets", "mobile-accessories",
    "mens-watches", "womens-watches", "motorcycle", "vehicle",
}

FEATURES = [
    "total",               # importe total antes de descuentos
    "totalProducts",       # nº de productos distintos
    "totalQuantity",       # nº total de unidades
    "avg_item_price",      # precio medio por unidad
    "items_per_product",   # unidades por producto distinto
    "discount_ratio",      # % de descuento sobre el total
    "max_price",           # precio del producto más caro
    "max_qty",             # mayor cantidad de un mismo producto
    "max_disc",            # mayor descuento aplicado a un producto
    "n_categories",        # nº de categorías distintas
    "risk_units",          # unidades de categorías de alto riesgo
    "risk_share",          # % del importe que es de categorías de alto riesgo
]


def calcular_features(productos, categoria_por_id):
    """Calcula las variables del modelo para un carrito.

    productos: lista de dicts con 'id', 'price', 'quantity' y 'discountPercentage'.
    categoria_por_id: dict {id_producto: categoría}.
    """
    total = sum(p["price"] * p["quantity"] for p in productos)
    total_desc = sum(p["price"] * p["quantity"] * (1 - p["discountPercentage"] / 100) for p in productos)
    unidades = sum(p["quantity"] for p in productos)
    cats = [categoria_por_id.get(p["id"], "desconocida") for p in productos]
    riesgo = [c in CATEGORIAS_RIESGO for c in cats]
    importe_riesgo = sum(p["price"] * p["quantity"] for p, r in zip(productos, riesgo) if r)

    # Algunos carritos de la API traen el mismo producto en varias líneas: se agrupan por id
    # para contar bien los productos distintos y la cantidad real de cada uno.
    unidades_por_producto = {}
    for p in productos:
        unidades_por_producto[p["id"]] = unidades_por_producto.get(p["id"], 0) + p["quantity"]
    distintos = len(unidades_por_producto)

    return {
        "total": round(total, 2),
        "totalProducts": distintos,
        "totalQuantity": unidades,
        "avg_item_price": round(total / unidades, 2),
        "items_per_product": round(unidades / distintos, 2),
        "discount_ratio": round((total - total_desc) / total, 4),
        "max_price": max(p["price"] for p in productos),
        "max_qty": max(unidades_por_producto.values()),
        "max_disc": max(p["discountPercentage"] for p in productos),
        "n_categories": len(set(cats)),
        "risk_units": sum(p["quantity"] for p, r in zip(productos, riesgo) if r),
        "risk_share": round(importe_riesgo / total, 4),
    }


# Reglas antifraude: (nombre, descripción, puntos, condición)
REGLAS = [
    ("alto_valor", "Importe total superior a 5.000 €", 2.0,
     lambda f: f["total"] > 5000),
    ("abuso_descuentos", "Descuento > 15 % con más de 10 unidades", 2.0,
     lambda f: f["discount_ratio"] > 0.15 and f["totalQuantity"] > 10),
    ("reventa", "3 o más unidades de categorías de alto riesgo (electrónica, relojes, vehículos)", 1.5,
     lambda f: f["risk_units"] >= 3),
    ("acaparamiento", "5 unidades de un mismo producto y más de 15 unidades en total", 1.0,
     lambda f: f["max_qty"] >= 5 and f["totalQuantity"] > 15),
]


def puntos_riesgo(f):
    """Devuelve (puntos totales, lista de reglas activadas) para un dict de features."""
    activadas = [(nombre, desc, pts) for nombre, desc, pts, cond in REGLAS if cond(f)]
    return sum(pts for _, _, pts in activadas), activadas


def etiquetar(df, semilla=42):
    """Genera la etiqueta de fraude de forma probabilística.

    Cuantos más puntos de riesgo tiene un carrito, más probable es que un analista lo
    haya marcado como fraude, pero no es seguro (simula errores y fraudes no detectados).
    """
    puntos = df.apply(lambda fila: puntos_riesgo(fila)[0], axis=1)
    prob = 1 / (1 + np.exp(-2.5 * (puntos - 2.0)))
    rng = np.random.default_rng(semilla)
    return pd.Series(rng.binomial(1, prob), index=df.index, name="is_suspicious"), puntos, prob
