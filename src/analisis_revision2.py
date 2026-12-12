"""
ÑAWPAQ PACHA — Análisis de la segunda revisión (SoftwareX, SOFTX-D-26-01450R1).

Usa la misma evaluación con origen móvil (2020–2025) que entrenar_modelo.py y
escribe outputs/revision2.json con:
  1. calibración por año de prueba (con las predicciones de la evaluación);
  2. umbral de alerta elegido de forma prospectiva (solo con años anteriores);
  3. aporte de la historia de fuego frente a las variables ambientales;
  4. sensibilidad al NDVI disponible en la fecha de emisión (NDVI de t−2);
  5. sensibilidad a los parámetros del random forest.
Uso: python src/analisis_revision2.py   (después de python main.py --datos-reales)
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

import config as C
from entrenar_modelo import ajustar, probabilidad

FUEGO = ["frec_hist_mes", "focos_lag1", "focos_lag2", "focos_12m", "focos_mismo_mes_ant",
         "vec_focos_lag1", "vec_focos_12m"]
ESTACION = ["mes_sin", "mes_cos"]
VARIABLES = [v for v in C.VARIABLES_MODELO if v not in C.VARIABLES_NASA]
AMBIENTE = [v for v in VARIABLES if v not in FUEGO + ESTACION]


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def calibracion_por_anio(ev):
    filas = []
    for anio, g in ev.groupby("anio"):
        y, p = g.hubo_incendio.to_numpy(), g.prob.to_numpy()
        lr = LogisticRegression(C=1e6).fit(_logit(p).reshape(-1, 1), y)
        filas.append({"anio": int(anio), "prevalencia_pct": round(100 * y.mean(), 1),
                      "prob_media_pct": round(100 * p.mean(), 1),
                      "pendiente_calibracion": round(float(lr.coef_[0][0]), 2),
                      "brier": round(brier_score_loss(y, p), 4),
                      "brier_referencia": round(brier_score_loss(y, g.frec_hist_mes), 4),
                      "auc": round(roc_auc_score(y, p), 3)})
    tramos = pd.cut(ev.prob, [0, .05, .1, .15, .2, .3, .5, 1])
    fiab = (ev.groupby(tramos, observed=True)
            .agg(n=("prob", "size"), prob_media=("prob", "mean"), frecuencia_observada=("hubo_incendio", "mean"))
            .round(3).reset_index().astype({"prob": str}).to_dict("records"))
    return {"por_anio": filas, "fiabilidad_conjunta": fiab}


def umbral_prospectivo(ev, recall_objetivo=0.70):
    """Para cada año Y, umbral = el más alto que alcanzó la sensibilidad objetivo en los años < Y."""
    rejilla = np.round(np.arange(0.05, 0.401, 0.01), 2)

    def cuenta(g, t):
        a, y = g.prob.to_numpy() >= t, g.hubo_incendio.to_numpy() == 1
        return np.array([(a & y).sum(), a.sum(), y.sum(), (a & ~y).sum(), (~y).sum()])

    filas, total, fijo = [], np.zeros(5), np.zeros(5)
    for Y in sorted(ev.anio.unique())[1:]:
        prev, act = ev[ev.anio < Y], ev[ev.anio == Y]
        t = max(t for t in rejilla if cuenta(prev, t)[0] / cuenta(prev, t)[2] >= recall_objetivo)
        s = cuenta(act, t); total += s; fijo += cuenta(act, 0.15)
        filas.append({"anio": int(Y), "umbral": float(t), "recall_pct": round(100 * s[0] / s[2], 1),
                      "precision_pct": round(100 * s[0] / s[1], 1), "falsas_alarmas_pct": round(100 * s[3] / s[4], 1)})
    r = lambda s: {"recall_pct": round(100 * s[0] / s[2], 1), "precision_pct": round(100 * s[0] / s[1], 1),
                   "falsas_alarmas_pct": round(100 * s[3] / s[4], 1)}
    return {"regla": f"umbral más alto con sensibilidad >= {recall_objetivo:.0%} en los años anteriores",
            "por_anio": filas, "conjunto_prospectivo": r(total), "conjunto_umbral_fijo_15": r(fijo)}


def _rf(n, hoja):
    return lambda: RandomForestClassifier(n_estimators=n, min_samples_leaf=hoja, max_features="sqrt",
                                          n_jobs=-1, random_state=C.SEMILLA)


def evaluar(hist, variables, crear=None):
    ys, ps = [], []
    for T in C.ANIOS_PRUEBA:
        tr, te = hist[hist.anio < T], hist[hist.anio == T]
        ps.append(probabilidad(ajustar(tr, variables, crear or _rf(300, 20)), te))
        ys.append(te.hubo_incendio.to_numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    return {"auc": round(roc_auc_score(y, p), 3), "brier": round(brier_score_loss(y, p), 4),
            "auc_por_anio": [round(roc_auc_score(a, b), 3) for a, b in zip(ys, ps)]}


def main():
    t0 = time.time()
    salida = {}
    ev = pd.read_csv(C.SALIDAS / "predicciones_evaluacion.csv", dtype={"ubigeo": str})
    salida["calibracion"] = calibracion_por_anio(ev)
    salida["umbral_prospectivo"] = umbral_prospectivo(ev)
    print(json.dumps(salida, indent=1, ensure_ascii=False))

    df = pd.read_csv(C.DATASET_MODELO, dtype={"ubigeo": str})
    hist = df[~df.es_pronostico].sort_values(["ubigeo", "anio", "mes"]).copy()

    # Aporte de cada bloque de variables (el calibrador siempre usa la referencia climatológica)
    salida["bloques"] = {
        "solo_referencia": {"auc": round(roc_auc_score(ev.hubo_incendio, ev.frec_hist_mes), 3)},
        "rf_historia_de_fuego_y_estacion": evaluar(hist, FUEGO + ESTACION),
        "rf_ambiente_y_estacion": evaluar(hist, AMBIENTE + ESTACION),
        "rf_completo": evaluar(hist, VARIABLES),
    }
    print("bloques", salida["bloques"], f"{time.time() - t0:.0f}s")

    # NDVI realmente disponible el día de emisión: usar el del mes t−2
    h2 = hist.copy()
    g = h2.groupby("ubigeo")
    for col in ("ndvi_lag1", "anom_ndvi_lag1"):
        h2[col] = g[col].shift(1)
    h2 = h2.dropna(subset=["ndvi_lag1", "anom_ndvi_lag1"])
    h2 = h2[h2.set_index(["ubigeo", "anio", "mes"]).index.isin(hist.set_index(["ubigeo", "anio", "mes"]).index)]
    salida["ndvi_t_menos_2"] = evaluar(h2, VARIABLES)
    print("ndvi t-2", salida["ndvi_t_menos_2"], f"{time.time() - t0:.0f}s")

    # Parámetros del random forest
    salida["parametros_rf"] = []
    for n in (100, 300, 500):
        for hoja in (5, 10, 20, 50):
            r = evaluar(hist, VARIABLES, _rf(n, hoja))
            salida["parametros_rf"].append({"arboles": n, "hoja_minima": hoja, **r})
            print("rf", n, hoja, r["auc"], f"{time.time() - t0:.0f}s")

    (C.SALIDAS / "revision2.json").write_text(json.dumps(salida, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
