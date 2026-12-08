

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Rendimiento académico · Proyecto final", page_icon="🎓", layout="wide")

# Paleta fija (el color sigue a la categoría, nunca al orden)
AZUL, NARANJA, VERDE_AGUA, AMARILLO, ROJO, GRIS = "#257de0", "#f47230", "#00b894", "#f2a600", "#ec4647", "#8a8a8a"
COLOR_SEG = {
    "Constantes de alto rendimiento": AZUL,
    "Estudian y trabajan": NARANJA,
    "Desvelados con potencial": VERDE_AGUA,
    "En riesgo académico": ROJO,
}
PLANTILLA = "plotly_white"
CALIF_MIN = 70  # mínima aprobatoria en el TecNM (escala 0–100)

NOMBRES = {
    "horas_estudio": "Horas de estudio por semana",
    "asistencia": "Asistencia (%)",
    "horas_sueno": "Horas de sueño por noche",
    "horas_trabajo": "Horas de trabajo remunerado por semana",
    "traslado_min": "Tiempo de traslado (min)",
    "promedio": "Promedio del semestre (0–100)",
}
UNIDAD = {"horas_estudio": "h", "asistencia": "%", "horas_sueno": "h", "horas_trabajo": "h",
          "traslado_min": "min", "promedio": "pts"}


# =============================================================================
# 0. DATASET SIMULADO CON INTENCIÓN PROPIA
# =============================================================================
@st.cache_data
def generar_datos(semilla: int = 2505, n: int = 240) -> pd.DataFrame:
    """Simula una encuesta anónima de hábitos + el promedio del semestre.

    Se parte de 4 perfiles latentes de alumno (que K-means deberá redescubrir):
    comprometidos, que trabajan, desvelados y en riesgo. Después se 'ensucian'
    los datos a propósito, como pasa en una encuesta real.
    """
    rng = np.random.default_rng(semilla)
    perfil = rng.choice(4, size=n, p=[0.28, 0.27, 0.25, 0.20])
    estudio_m = np.array([16, 9.5, 10, 4.5])[perfil]
    asist_m = np.array([94, 85, 80, 64])[perfil]
    sueno_m = np.array([7.4, 6.6, 4.8, 6.3])[perfil]
    trabajo_m = np.array([0, 24, 0, 6])[perfil]

    horas_estudio = rng.normal(estudio_m, 2.2).clip(0.5, 30)
    asistencia = rng.normal(asist_m, 4.5).clip(35, 100)
    horas_sueno = rng.normal(sueno_m, 0.55).clip(3.5, 9.5)
    horas_trabajo = np.where(trabajo_m > 0, rng.normal(trabajo_m, 4), 0).clip(0, 40)
    horas_trabajo = np.where(horas_trabajo < 5, 0, horas_trabajo)
    promedio = (38 + 1.05 * horas_estudio + 0.30 * asistencia + 1.4 * horas_sueno
                - 0.08 * horas_trabajo + rng.normal(0, 3.2, n)).clip(40, 100)

    df = pd.DataFrame({
        "id_alumno": [f"A-{i:03d}" for i in range(1, n + 1)],  # seudónimo, sin no. de control
        "carrera": rng.choice(["ISC", "IND", "IGE", "IEM"], n, p=[.32, .26, .24, .18]),
        "semestre": rng.integers(1, 10, n),
        "turno": rng.choice(["Matutino", "Vespertino"], n, p=[.6, .4]),
        "horas_estudio": horas_estudio.round(1),
        "asistencia": asistencia.round(1),
        "horas_sueno": horas_sueno.round(1),
        "horas_trabajo": horas_trabajo.round(0),
        "traslado_min": rng.gamma(4, 12, n).round(0),
        "promedio": promedio.round(1),
    })
    df["trabaja"] = np.where(df.horas_trabajo > 0, "Sí", "No")

    # --- Problemas de calidad diseñados ---------------------------------
    # a) Preguntas sin contestar (faltantes)
    df.loc[rng.choice(n, 19, replace=False), "horas_estudio"] = np.nan
    df.loc[rng.choice(n, 14, replace=False), "horas_sueno"] = np.nan
    df.loc[rng.choice(n, 9, replace=False), "asistencia"] = np.nan
    # b) Errores de captura: escribieron horas al MES en lugar de a la semana
    err = rng.choice(df.index[df.horas_estudio.notna()], 6, replace=False)
    df.loc[err, "horas_estudio"] = [60, 72, 80, 85, 90, 99]
    # c) Asistencia imposible (> 100 %) por doble registro
    df.loc[rng.choice(n, 3, replace=False), "asistencia"] = [104.0, 108.5, 112.0]
    # d) Traslados extremos reales (alumnos de municipios lejanos)
    df.loc[rng.choice(n, 4, replace=False), "traslado_min"] = [185, 210, 240, 300]
    # e) Anomalía real del problema: alumnos que abandonaron a mitad de semestre
    aband = rng.choice(df.index[perfil == 3], 4, replace=False)
    df.loc[aband, "promedio"] = [42.0, 45.5, 48.0, 51.0]
    df.loc[aband, "asistencia"] = [38.0, 41.0, 44.0, 40.0]
    return df


def tukey(s: pd.Series):
    q1, q3 = s.quantile([.25, .75])
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr, iqr


@st.cache_data
def limpiar(crudo: pd.DataFrame):
    """3 técnicas: imputación por mediana -> winsorización (Tukey / límite lógico) -> z-score."""
    df = crudo.copy()
    bitacora = []
    # 1) Imputación por mediana (por carrera para respetar diferencias entre grupos)
    for col in ["horas_estudio", "horas_sueno", "asistencia"]:
        n_na = int(df[col].isna().sum())
        df[col] = df.groupby("carrera")[col].transform(lambda s: s.fillna(s.median()))
        bitacora.append(("Imputación por mediana", NOMBRES[col], n_na))
    # 2) Winsorización (capping)
    _, sup, _ = tukey(df.horas_estudio)
    n_c = int((df.horas_estudio > sup).sum())
    df["horas_estudio"] = df.horas_estudio.clip(upper=round(sup, 1))
    bitacora.append(("Winsorización (límite superior de Tukey)", NOMBRES["horas_estudio"], n_c))
    n_c = int((df.asistencia > 100).sum())
    df["asistencia"] = df.asistencia.clip(upper=100)
    bitacora.append(("Winsorización (límite lógico 100 %)", NOMBRES["asistencia"], n_c))
    p99 = df.traslado_min.quantile(.99)
    n_c = int((df.traslado_min > p99).sum())
    df["traslado_min"] = df.traslado_min.clip(upper=round(p99))
    bitacora.append(("Winsorización (percentil 99)", NOMBRES["traslado_min"], n_c))
    # El promedio NO se recorta: sus atípicos son alumnos reales que hay que atender
    return df, pd.DataFrame(bitacora, columns=["Técnica", "Variable", "Registros modificados"])


VARS_KMEANS = ["horas_estudio", "asistencia", "horas_sueno", "horas_trabajo", "promedio"]


@st.cache_data
def segmentar(limpio: pd.DataFrame):
    """3) Estandarización z-score + K-means; k por coeficiente de silueta."""
    Z = StandardScaler().fit_transform(limpio[VARS_KMEANS])
    siluetas = {}
    modelos = {}
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z)
        siluetas[k] = silhouette_score(Z, km.labels_)
        modelos[k] = km.labels_
    return Z, pd.Series(siluetas, name="silueta"), modelos


def nombrar_segmentos(df: pd.DataFrame, etiquetas) -> pd.Series:
    """Asigna nombres con lenguaje del problema a partir de los centroides."""
    perfil = df.assign(seg=etiquetas).groupby("seg")[VARS_KMEANS].mean()
    nombres = {}
    orden = perfil.promedio.sort_values()
    nombres[orden.index[-1]] = "Constantes de alto rendimiento"
    nombres[orden.index[0]] = "En riesgo académico"
    for s in orden.index[1:-1]:
        if perfil.loc[s, "horas_trabajo"] > 12 and "Estudian y trabajan" not in nombres.values():
            nombres[s] = "Estudian y trabajan"
        elif perfil.loc[s, "horas_sueno"] < 6 and "Desvelados con potencial" not in nombres.values():
            nombres[s] = "Desvelados con potencial"
        else:
            nombres[s] = f"Intermedio {s + 1}"
    return pd.Series(etiquetas, index=df.index).map(nombres)


ACCIONES = {
    "Constantes de alto rendimiento": "Invitarlos como **mentores pares** (horas de servicio social) y postularlos a becas de excelencia. No requieren tutoría intensiva.",
    "Estudian y trabajan": "Ofrecer **asesorías en línea y en horario vespertino**, material asíncrono y prioridad en horarios compactos al reinscribirse.",
    "Desvelados con potencial": "Taller de **hábitos de sueño y gestión del tiempo** con Psicopedagogía; revisar entregas que vencen de madrugada.",
    "En riesgo académico": "**Tutoría individual obligatoria** cada semana y alerta temprana cuando la asistencia baje de 80 %.",
}


# =============================================================================
# DATOS Y FILTROS
# =============================================================================
crudo = generar_datos()
limpio, bitacora = limpiar(crudo)
Z, siluetas, modelos = segmentar(limpio)
k_opt = int(siluetas.idxmax())
limpio["segmento"] = nombrar_segmentos(limpio, modelos[k_opt])

st.sidebar.header("🎛️ Filtros")
st.sidebar.caption("Afectan el resumen, la exploración y la inferencia.")
f_carrera = st.sidebar.multiselect("Carrera", ["ISC", "IND", "IGE", "IEM"], default=["ISC", "IND", "IGE", "IEM"],
                                   help="ISC Sistemas · IND Industrial · IGE Gestión Empresarial · IEM Electromecánica")
f_turno = st.sidebar.multiselect("Turno", ["Matutino", "Vespertino"], default=["Matutino", "Vespertino"])
f_sem = st.sidebar.slider("Semestre", 1, 9, (1, 9))
alpha = st.sidebar.select_slider("Nivel de significancia α", [0.01, 0.05, 0.10], value=0.05)

mascara = limpio.carrera.isin(f_carrera) & limpio.turno.isin(f_turno) & limpio.semestre.between(*f_sem)
df = limpio[mascara].copy()
df_crudo = crudo[mascara].copy()
st.sidebar.caption(f"Alumnos seleccionados: **{len(df)}** de {len(limpio)}")
if len(df) < 20:
    st.warning("Con estos filtros quedan menos de 20 alumnos. Amplía la selección para que el análisis sea confiable.")
    st.stop()

# --- cálculos que alimentan el resumen ---
g_no = df.loc[df.trabaja == "No", "promedio"]
g_si = df.loc[df.trabaja == "Sí", "promedio"]
brecha = g_no.mean() - g_si.mean()
r_est, p_r_est = stats.pearsonr(df.horas_estudio, df.promedio)
pct_riesgo = (df.promedio < CALIF_MIN).mean() * 100
seg_f = df.segmento.value_counts()
n_riesgo_seg = int(seg_f.get("En riesgo académico", 0))
pend = stats.linregress(df.horas_estudio, df.promedio).slope

# =============================================================================
# ENCABEZADO + KPIs (lo más importante arriba a la izquierda)
# =============================================================================
st.title("🎓 ¿A quién apoyar primero?")
st.markdown("##### Rendimiento académico y asignación de tutorías · Ingenierías, TecNM Campus Cuautla")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Alumnos a tutoría prioritaria", f"{n_riesgo_seg}",
          help="Alumnos del segmento 'En riesgo académico' encontrado con K-means.")
k2.metric("Promedio reprobatorio (< 70)", f"{pct_riesgo:.1f} %",
          delta=f"{pct_riesgo - 10:+.1f} pts vs. meta 10 %", delta_color="inverse",
          help="Meta institucional supuesta: no más de 10 % de alumnos con promedio reprobatorio.")
k3.metric("Cada hora extra de estudio", f"+{pend:.2f} pts", help=f"Pendiente de la regresión. r de Pearson = {r_est:.2f}")
k4.metric("Brecha: trabaja vs. no trabaja", f"−{brecha:.1f} pts", delta_color="off",
          help="Diferencia de promedios; ver prueba t en la pestaña 4.")

st.info(
    f"**Mensaje principal.** Las horas de estudio y la asistencia explican la mayor parte del promedio "
    f"(r = {r_est:.2f}). Los alumnos que trabajan obtienen en promedio **{brecha:.1f} puntos menos**, y "
    f"**{n_riesgo_seg} alumnos** forman un segmento en riesgo que debe recibir tutoría individual primero. "
    "La recomendación completa está en la pestaña ⑥."
)

t1, t2, t3, t4, t5, t6 = st.tabs(["① Situación y datos", "② Exploración", "③ Limpieza",
                                   "④ Inferencia", "⑤ Segmentos", "⑥ Conclusión"])

# =============================================================================
# 1. SITUACIÓN, DATOS Y ÉTICA
# =============================================================================
with t1:
    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("Situación")
        st.markdown(
            "La Coordinación de Tutorías de las ingenierías cuenta con **pocas horas de tutor** por semestre y hoy "
            "las reparte por orden de solicitud. Muchos alumnos que más lo necesitan nunca la piden. "
            "Se propone usar una encuesta de hábitos para decidir con datos."
        )
        st.success("**Pregunta de decisión:** ¿a qué alumnos se debe asignar primero la tutoría el próximo semestre, "
                   "y qué tipo de apoyo necesita cada grupo?")
        st.markdown(
            "**Preguntas de análisis**\n"
            "1. ¿Cómo se distribuye el promedio y quiénes son anómalos? *(U2)*\n"
            "2. ¿Los alumnos que trabajan tienen un promedio distinto? *(t de Student)*\n"
            "3. ¿Cuánto se asocian las horas de estudio con el promedio? *(regresión y Pearson)*\n"
            "4. ¿Qué perfiles de alumno existen? *(K-means)*"
        )
        st.subheader("Descripción del dataset")
        dicc = pd.DataFrame([
            ["id_alumno", "Seudónimo (A-001…)", "Cualitativa nominal", "Asignado al anonimizar"],
            ["carrera", "ISC, IND, IGE, IEM", "Cualitativa nominal", "Control escolar"],
            ["semestre", "1 a 9", "Cuantitativa discreta (ordinal)", "Control escolar"],
            ["turno", "Matutino / Vespertino", "Cualitativa nominal", "Control escolar"],
            ["trabaja", "Sí / No", "Cualitativa dicotómica", "Derivada de horas_trabajo"],
            ["horas_estudio", "h por semana", "Cuantitativa continua", "Encuesta"],
            ["asistencia", "% de clases", "Cuantitativa continua", "Lista de asistencia"],
            ["horas_sueno", "h por noche", "Cuantitativa continua", "Encuesta"],
            ["horas_trabajo", "h por semana", "Cuantitativa continua", "Encuesta"],
            ["traslado_min", "min de casa al TEC", "Cuantitativa discreta", "Encuesta"],
            ["promedio", "0 a 100", "Cuantitativa continua (variable respuesta)", "Control escolar"],
        ], columns=["Variable", "Valores", "Tipo", "Fuente"])
        st.dataframe(dicc, hide_index=True, width="stretch")
        st.caption(
            f"**Fuente:** dataset **simulado** por la autora ({len(crudo)} alumnos, semilla 2505) con reglas propias: "
            "4 perfiles latentes de alumno y problemas de calidad introducidos a propósito (faltantes, errores de "
            "captura y atípicos). No proviene de internet ni de ejemplos de clase."
        )
    with c2:
        st.subheader("Ética y privacidad")
        st.markdown(
            "**Riesgo identificado.** Son datos personales de estudiantes (calificaciones, trabajo, sueño). "
            "Si se filtran o se usan mal, pueden **estigmatizar** a un alumno o usarse para sancionarlo.\n\n"
            "**Protocolo de manejo ético**\n"
            "1. **Consentimiento informado:** la encuesta explica el fin (asignar tutorías) y es voluntaria.\n"
            "2. **Minimización:** solo se piden las variables necesarias; sin nombre, CURP, ni teléfono.\n"
            "3. **Seudonimización:** el número de control se reemplaza por `A-###`; la tabla de equivalencia "
            "la guarda solo la Coordinación de Tutorías, cifrada.\n"
            "4. **Acceso restringido:** el dashboard público muestra datos simulados; con datos reales "
            "solo lo verían tutores autorizados.\n"
            "5. **Uso limitado:** los segmentos sirven para **ofrecer apoyo**, nunca para sanciones ni becas negativas.\n"
            "6. **Conservación:** los datos se borran al terminar el semestre.\n"
            "7. **Marco legal:** Ley General de Protección de Datos Personales en Posesión de Sujetos Obligados "
            "(el TecNM es institución pública) y aviso de privacidad del plantel."
        )
        st.markdown(
            "**¿Por qué este dataset sirve para la pregunta?** Combina el resultado (promedio) con factores "
            "**modificables** por la institución (estudio, asistencia, sueño, carga laboral). Eso permite "
            "medir asociaciones, comparar grupos y formar perfiles a los que se les puede ofrecer un apoyo distinto."
        )
    with st.expander("Ver los datos crudos (antes de limpiar)"):
        st.dataframe(crudo, hide_index=True, width="stretch")
        st.download_button("⬇️ Descargar CSV crudo", crudo.to_csv(index=False).encode("utf-8"),
                           "alumnos_crudo.csv", "text/csv")

# =============================================================================
# 2. ESTADÍSTICA DESCRIPTIVA Y EXPLORATORIA
# =============================================================================
with t2:
    st.subheader("Medidas descriptivas (datos limpios)")
    cols_num = ["promedio", "horas_estudio", "asistencia", "horas_sueno", "horas_trabajo", "traslado_min"]
    desc = pd.DataFrame({
        "Media": df[cols_num].mean(), "Mediana": df[cols_num].median(),
        "Desv. estándar": df[cols_num].std(), "Mínimo": df[cols_num].min(),
        "Máximo": df[cols_num].max(),
    })
    desc["Rango"] = desc["Máximo"] - desc["Mínimo"]
    desc.index = [NOMBRES[c] for c in desc.index]
    st.dataframe(desc.round(2), width="stretch")

    var = st.selectbox("Variable a explorar", cols_num, format_func=lambda c: NOMBRES[c])
    s = df[var]
    li, ls, iqr = tukey(s)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Media", f"{s.mean():.2f} {UNIDAD[var]}")
    m2.metric("Mediana", f"{s.median():.2f} {UNIDAD[var]}")
    m3.metric("Desv. estándar", f"{s.std():.2f}")
    m4.metric("Rango", f"{s.max() - s.min():.2f}")

    g1, g2 = st.columns(2)
    with g1:
        fig = px.histogram(df, x=var, nbins=25, template=PLANTILLA, color_discrete_sequence=[AZUL],
                           labels={var: NOMBRES[var]}, title="Histograma")
        fig.add_vline(s.mean(), line_dash="dash", line_color="#333", annotation_text="media")
        fig.add_vline(s.median(), line_dash="dot", line_color=NARANJA, annotation_text="mediana",
                      annotation_position="bottom left")
        fig.update_layout(bargap=0.05, yaxis_title="Alumnos")
        st.plotly_chart(fig, width="stretch")
    with g2:
        fig = px.box(df, y=var, points="outliers", template=PLANTILLA, color_discrete_sequence=[AZUL],
                     labels={var: NOMBRES[var]}, title="Diagrama de caja (puntos = atípicos de Tukey)",
                     hover_data=["id_alumno", "carrera"])
        st.plotly_chart(fig, width="stretch")

    sesgo = s.skew()
    st.markdown(
        f"**Interpretación.** La media ({s.mean():.1f}) y la mediana ({s.median():.1f}) "
        + ("son muy parecidas, la distribución es casi simétrica. " if abs(sesgo) < 0.5 else
           f"difieren: la distribución tiene **sesgo {'a la derecha' if sesgo > 0 else 'a la izquierda'}** "
           f"(asimetría = {sesgo:.2f}), por eso la mediana representa mejor al alumno típico. ")
        + f"La desviación estándar ({s.std():.1f}) indica qué tanto varían los alumnos entre sí."
    )

    st.subheader("Regla de Tukey (IQR) sobre el promedio")
    li_p, ls_p, iqr_p = tukey(df.promedio)
    atip = df[(df.promedio < li_p) | (df.promedio > ls_p)]
    st.markdown(
        f"Q1 − 1.5·IQR = **{li_p:.1f}** y Q3 + 1.5·IQR = **{ls_p:.1f}** (IQR = {iqr_p:.1f}). "
        f"Se detectan **{len(atip)} alumnos atípicos** con promedio por debajo del límite inferior."
    )
    if len(atip) and atip.asistencia.mean() < 60:
        st.dataframe(atip[["id_alumno", "carrera", "semestre", "promedio", "asistencia", "horas_estudio"]]
                     .sort_values("promedio"), hide_index=True, width="stretch")
        st.warning(
            "**Explicación de la anomalía.** No son errores: todos tienen asistencia de alrededor del 40 %. "
            "Corresponden a alumnos que **dejaron de asistir a mitad del semestre** (abandono silencioso). "
            "Por eso no se eliminan ni se recortan: son justamente los casos que la tutoría debe atender."
        )

    st.subheader("Comparación entre subgrupos")
    grupo = st.radio("Comparar el promedio por", ["trabaja", "turno", "carrera"], horizontal=True,
                     format_func={"trabaja": "¿Trabaja?", "turno": "Turno", "carrera": "Carrera"}.get)
    fig = px.box(df, x=grupo, y="promedio", color=grupo, points="all", template=PLANTILLA,
                 color_discrete_sequence=[AZUL, NARANJA, VERDE_AGUA, AMARILLO],
                 labels={"promedio": NOMBRES["promedio"]}, hover_data=["id_alumno"])
    fig.add_hline(CALIF_MIN, line_dash="dash", line_color=ROJO, annotation_text="mínima aprobatoria 70")
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, width="stretch")
    tabla_g = df.groupby(grupo).promedio.agg(n="count", media="mean", mediana="median", desv="std").round(2)
    tabla_g["% reprobatorio"] = df.groupby(grupo).promedio.apply(lambda x: (x < CALIF_MIN).mean() * 100).round(1)
    st.dataframe(tabla_g, width="stretch")
    peor = tabla_g["media"].idxmin()
    etiqueta_peor = {"Sí": "los que trabajan", "No": "los que no trabajan"}.get(peor, peor)
    st.success(
        f"**Conclusión accionable.** El subgrupo con menor promedio es **{etiqueta_peor}** "
        f"({tabla_g.loc[peor, 'media']:.1f} pts, {tabla_g.loc[peor, '% reprobatorio']:.1f} % reprobatorio). "
        + ("La diferencia por *trabajo* es la más marcada: los apoyos deben adaptarse a quienes trabajan "
           "(horarios y asesoría en línea). " if grupo == "trabaja" else
           "Compara también por '¿Trabaja?': ahí la diferencia es mayor que por turno o carrera, "
           "lo que indica que el apoyo debe definirse por situación del alumno y no por carrera.")
    )

# =============================================================================
# 3. LIMPIEZA
# =============================================================================
with t3:
    st.subheader("Problemas de calidad encontrados en los datos crudos")
    prob = pd.DataFrame({
        "Faltantes": crudo[cols_num].isna().sum().values,
        "Valores imposibles o atípicos": [
            0,
            int((crudo.horas_estudio > tukey(crudo.horas_estudio.dropna())[1]).sum()),
            int((crudo.asistencia > 100).sum()),
            0, 0,
            int((crudo.traslado_min > crudo.traslado_min.quantile(.99)).sum()),
        ],
    }, index=[NOMBRES[c] for c in cols_num])
    st.dataframe(prob, width="stretch")

    st.subheader("Técnicas aplicadas y justificación")
    st.markdown(
        "| Técnica | Dónde | ¿Por qué esta y no otra? |\n|---|---|---|\n"
        "| **1. Imputación por mediana** (por carrera) | horas de estudio, sueño y asistencia | Las variables tienen "
        "atípicos y sesgo; la **media** se jalaría hacia los errores de captura (99 h), la mediana no. Eliminar las "
        "filas perdería ~15 % de los alumnos. Se calcula por carrera porque cada carrera tiene cargas distintas. |\n"
        "| **2. Winsorización (capping)** | horas de estudio (límite de Tukey), asistencia (100 %), traslado (p99) | "
        "Los valores son errores de captura o extremos reales: **recortar** conserva al alumno en el análisis sin "
        "que un dato imposible domine la regresión. El promedio NO se recorta porque sus atípicos son reales. |\n"
        "| **3. Estandarización z-score** | 5 variables de K-means | K-means usa distancias: sin escalar, la "
        "asistencia (0–100) pesaría más que el sueño (4–9). Se elige **z-score y no min-max** porque min-max depende "
        "del mínimo y máximo, que son sensibles a los atípicos que quedan. |"
    )
    st.dataframe(bitacora, hide_index=True, width="stretch")

    st.subheader("Antes y después")
    v_cmp = st.selectbox("Variable", ["horas_estudio", "asistencia", "horas_sueno", "traslado_min"],
                         format_func=lambda c: NOMBRES[c], key="v_cmp")
    comp = pd.concat([
        df_crudo[[v_cmp]].assign(Versión="Antes (crudo)"),
        df[[v_cmp]].assign(Versión="Después (limpio)"),
    ])
    b1, b2 = st.columns(2)
    with b1:
        fig = px.box(comp, x="Versión", y=v_cmp, color="Versión", template=PLANTILLA, points="outliers",
                     color_discrete_sequence=[GRIS, AZUL], labels={v_cmp: NOMBRES[v_cmp]})
        fig.update_layout(showlegend=False, title="Distribución")
        st.plotly_chart(fig, width="stretch")
    with b2:
        resumen = pd.DataFrame({
            "Antes": [df_crudo[v_cmp].isna().sum(), df_crudo[v_cmp].mean(), df_crudo[v_cmp].median(),
                      df_crudo[v_cmp].std(), df_crudo[v_cmp].max()],
            "Después": [df[v_cmp].isna().sum(), df[v_cmp].mean(), df[v_cmp].median(), df[v_cmp].std(),
                        df[v_cmp].max()],
        }, index=["Faltantes", "Media", "Mediana", "Desv. estándar", "Máximo"]).round(2)
        st.dataframe(resumen, width="stretch")
        st.caption("La media y la desviación estándar bajan al quitar los errores; la mediana casi no cambia "
                   "(por eso fue buena idea imputar con ella).")

    st.markdown("**¿Cómo cambia el resultado del análisis?**")
    crudo_ok = df_crudo.dropna(subset=["horas_estudio"])
    r_antes, _ = stats.pearsonr(crudo_ok.horas_estudio, crudo_ok.promedio)
    pend_antes = stats.linregress(crudo_ok.horas_estudio, crudo_ok.promedio).slope
    n_sin_imputar = len(df_crudo.dropna(subset=["horas_estudio", "horas_sueno", "asistencia"]))
    a1, a2, a3 = st.columns(3)
    a1.metric("r de Pearson (estudio vs. promedio)", f"{r_est:.2f}", f"{r_est - r_antes:+.2f} vs. crudo ({r_antes:.2f})")
    a2.metric("Pendiente (pts por hora)", f"{pend:.2f}", f"{pend - pend_antes:+.2f} vs. crudo ({pend_antes:.2f})")
    a3.metric("Alumnos que se conservan", f"{len(df)}", f"+{len(df) - n_sin_imputar} vs. borrar filas con faltantes")
    fig = go.Figure()
    fig.add_scatter(x=crudo_ok.horas_estudio, y=crudo_ok.promedio, mode="markers", name="Antes (crudo)",
                    marker=dict(color=GRIS, size=8, opacity=.6))
    fig.add_scatter(x=df.horas_estudio, y=df.promedio, mode="markers", name="Después (limpio)",
                    marker=dict(color=AZUL, size=8, opacity=.6, line=dict(color="white", width=1)))
    fig.update_layout(template=PLANTILLA, xaxis_title=NOMBRES["horas_estudio"], yaxis_title=NOMBRES["promedio"],
                      title="Los 6 errores de captura (60–99 h) escondían la relación real (ahora recortados al límite de Tukey)", legend=dict(orientation="h"))
    st.plotly_chart(fig, width="stretch")
    st.success(
        f"Con los datos crudos, la correlación era de solo **{r_antes:.2f}** y la pendiente de {pend_antes:.2f}: "
        f"parecía que estudiar casi no importaba. Tras la limpieza sube a **{r_est:.2f}** con pendiente de {pend:.2f} "
        "pts por hora. **Sin limpieza, la Coordinación habría descartado el estudio como factor clave.**"
    )

# =============================================================================
# 4. ANÁLISIS INFERENCIAL
# =============================================================================
with t4:
    st.subheader("A) Prueba t de Student: ¿trabajar se asocia con un promedio distinto?")
    st.latex(r"H_0:\ \mu_{\text{no trabaja}} = \mu_{\text{trabaja}} \qquad "
             r"H_1:\ \mu_{\text{no trabaja}} \neq \mu_{\text{trabaja}}")
    if len(g_no) < 3 or len(g_si) < 3:
        st.warning("No hay suficientes alumnos en ambos grupos con los filtros actuales.")
    else:
        lev_p = stats.levene(g_no, g_si).pvalue
        var_iguales = lev_p >= 0.05
        t_stat, p_t = stats.ttest_ind(g_no, g_si, equal_var=var_iguales)
        n1, n2 = len(g_no), len(g_si)
        if var_iguales:
            gl = n1 + n2 - 2
            sp = np.sqrt(((n1 - 1) * g_no.var() + (n2 - 1) * g_si.var()) / gl)
            ee = sp * np.sqrt(1 / n1 + 1 / n2)
        else:
            v1, v2 = g_no.var() / n1, g_si.var() / n2
            ee = np.sqrt(v1 + v2)
            gl = (v1 + v2) ** 2 / (v1 ** 2 / (n1 - 1) + v2 ** 2 / (n2 - 1))
        tc = stats.t.ppf(0.975, gl)
        ic = (brecha - tc * ee, brecha + tc * ee)
        d_cohen = brecha / np.sqrt(((n1 - 1) * g_no.var() + (n2 - 1) * g_si.var()) / (n1 + n2 - 2))

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Diferencia de medias", f"{brecha:.2f} pts")
        c2.metric("Estadístico t", f"{t_stat:.2f}")
        c3.metric("Valor p (dos colas)", f"{p_t:.2e}")
        c4.metric("IC 95 % de la diferencia", f"[{ic[0]:.1f}, {ic[1]:.1f}]")
        fig = go.Figure()
        for nombre, g, col in [("No trabaja", g_no, AZUL), ("Trabaja", g_si, NARANJA)]:
            m = g.mean(); e = stats.t.ppf(0.975, len(g) - 1) * g.std() / np.sqrt(len(g))
            fig.add_scatter(x=[m], y=[nombre], mode="markers", marker=dict(size=14, color=col),
                            error_x=dict(type="data", array=[e], thickness=2, width=8), name=nombre,
                            hovertemplate=f"{nombre}: media %{{x:.1f}} ± {e:.1f} (IC 95 %)<extra></extra>")
        fig.update_layout(template=PLANTILLA, height=220, showlegend=False, xaxis_title="Promedio (media ± IC 95 %)",
                          margin=dict(t=20, b=40))
        st.plotly_chart(fig, width="stretch")

        if p_t < alpha:
            st.success(
                f"**Interpretación.** p = {p_t:.2e} < α = {alpha}: se **rechaza H₀**. Con 95 % de confianza, los "
                f"alumnos que no trabajan tienen entre **{ic[0]:.1f} y {ic[1]:.1f} puntos más** de promedio. "
                f"Como el intervalo no incluye el 0, la diferencia es real y el tamaño del efecto es "
                f"{'grande' if abs(d_cohen) >= .8 else 'mediano' if abs(d_cohen) >= .5 else 'pequeño'} (d de Cohen = {d_cohen:.2f})."
            )
        else:
            st.error(f"p = {p_t:.3f} ≥ α = {alpha}: no se rechaza H₀; con estos filtros no hay evidencia de diferencia.")

        with st.expander("Verificación de supuestos de la prueba t"):
            sh1, sh2 = stats.shapiro(g_no).pvalue, stats.shapiro(g_si).pvalue
            st.markdown(
                f"- **Independencia:** cada alumno responde una sola vez y pertenece a un solo grupo ✔️\n"
                f"- **Normalidad (Shapiro–Wilk):** no trabaja p = {sh1:.3f}, trabaja p = {sh2:.3f}. "
                + ("Ambos ≥ 0.05, no se rechaza normalidad ✔️" if min(sh1, sh2) >= .05 else
                   f"Hay desviación de la normalidad, pero con n = {n1} y {n2} el Teorema del Límite Central "
                   "hace robusta la prueba t ⚠️") + "\n"
                f"- **Igualdad de varianzas (Levene):** p = {lev_p:.3f} → "
                + ("varianzas iguales, se usa la t de Student clásica ✔️" if var_iguales else
                   "varianzas distintas, se usa la **corrección de Welch** ⚠️")
            )

    st.divider()
    st.subheader("B) Regresión lineal simple y correlación de Pearson")
    x_var = st.selectbox("Variable explicativa (X)", ["horas_estudio", "asistencia", "horas_sueno", "horas_trabajo", "traslado_min"],
                         format_func=lambda c: NOMBRES[c])
    st.latex(r"H_0:\ \rho = 0 \ (\beta_1 = 0) \qquad H_1:\ \rho \neq 0")
    reg = stats.linregress(df[x_var], df.promedio)
    r2 = reg.rvalue ** 2
    resid = df.promedio - (reg.intercept + reg.slope * df[x_var])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("r de Pearson", f"{reg.rvalue:.3f}")
    c2.metric("R²", f"{r2 * 100:.1f} %")
    c3.metric("Pendiente β₁", f"{reg.slope:.3f}")
    c4.metric("Valor p", f"{reg.pvalue:.2e}")
    gc1, gc2 = st.columns([3, 2])
    with gc1:
        fig = px.scatter(df, x=x_var, y="promedio", template=PLANTILLA, color_discrete_sequence=[AZUL],
                         opacity=.65, hover_data=["id_alumno", "carrera"],
                         labels={x_var: NOMBRES[x_var], "promedio": NOMBRES["promedio"]})
        xs = np.linspace(df[x_var].min(), df[x_var].max(), 50)
        fig.add_scatter(x=xs, y=reg.intercept + reg.slope * xs, mode="lines", name="Recta de regresión",
                        line=dict(color=NARANJA, width=3))
        fig.update_layout(title=f"ŷ = {reg.intercept:.2f} + {reg.slope:.3f}·X", showlegend=False)
        st.plotly_chart(fig, width="stretch")
    with gc2:
        fig = px.scatter(x=reg.intercept + reg.slope * df[x_var], y=resid, template=PLANTILLA, opacity=.6,
                         color_discrete_sequence=[GRIS], labels={"x": "Valor ajustado ŷ", "y": "Residuo"},
                         title="Residuos vs. ajustados")
        fig.add_hline(0, line_dash="dash")
        st.plotly_chart(fig, width="stretch")
    fuerza = "muy fuerte" if abs(reg.rvalue) >= .8 else "fuerte" if abs(reg.rvalue) >= .6 else \
        "moderada" if abs(reg.rvalue) >= .4 else "débil" if abs(reg.rvalue) >= .2 else "prácticamente nula"
    st.markdown(
        f"**Interpretación.** La correlación es **{fuerza} y {'positiva' if reg.rvalue > 0 else 'negativa'}** "
        f"(r = {reg.rvalue:.2f}). Por cada unidad adicional de *{NOMBRES[x_var].lower()}*, el promedio cambia en "
        f"**{reg.slope:+.2f} puntos** en promedio, y la variable explica el **{r2 * 100:.0f} %** de la variación del promedio. "
        + (f"Como p < {alpha}, la asociación es estadísticamente significativa." if reg.pvalue < alpha else
           f"Como p ≥ {alpha}, no hay evidencia de asociación lineal.")
    )
    with st.expander("Supuestos y limitaciones"):
        sh_r = stats.shapiro(resid).pvalue
        mitad = df[x_var] <= df[x_var].median()
        lev_r = stats.levene(resid[mitad], resid[~mitad]).pvalue
        st.markdown(
            f"- **Linealidad:** la nube de puntos sigue una tendencia recta (ver gráfica).\n"
            f"- **Normalidad de residuos (Shapiro–Wilk):** p = {sh_r:.3f} "
            + ("✔️" if sh_r >= .05 else "⚠️ (leve desviación; con n grande el efecto es menor)") + "\n"
            f"- **Homocedasticidad (Levene entre mitades de X):** p = {lev_r:.3f} "
            + ("✔️" if lev_r >= .05 else "⚠️ la varianza cambia con X") + "\n"
            "- **Independencia:** un registro por alumno ✔️\n\n"
            "**Limitaciones.** ⚠️ **Correlación no implica causalidad:** estudiar más se asocia con mejor promedio, "
            "pero también influyen variables de confusión (por ejemplo, quien trabaja estudia menos *y* duerme menos). "
            "La regresión simple usa una sola X, por lo que el R² no capta todos los factores. Los datos son simulados "
            "y transversales (un solo semestre); con datos reales habría que repetir el estudio y confirmar."
        )

# =============================================================================
# 5. K-MEANS
# =============================================================================
with t5:
    st.subheader("Selección de k con el coeficiente de silueta")
    st.caption("Variables (estandarizadas con z-score): horas de estudio, asistencia, sueño, horas de trabajo y "
               "promedio. Se segmenta a **toda la población** (no aplica filtros) para que los grupos sean estables.")
    s1, s2 = st.columns([2, 3])
    with s1:
        sil_df = siluetas.reset_index().rename(columns={"index": "k"})
        sil_df["Elegido"] = np.where(sil_df.k == k_opt, "k elegido", "otro k")
        fig = px.bar(sil_df, x="k", y="silueta", color="Elegido", template=PLANTILLA, text_auto=".2f",
                     color_discrete_map={"k elegido": AZUL, "otro k": "#c9d6e8"},
                     labels={"silueta": "Coeficiente de silueta"})
        fig.update_layout(showlegend=False, height=330, margin=dict(t=20))
        st.plotly_chart(fig, width="stretch")
    with s2:
        st.markdown(
            f"Se probó k = 2 a 8. El coeficiente de silueta más alto es **{siluetas[k_opt]:.2f} con k = {k_opt}**. "
            "La silueta mide qué tan cerca está cada alumno de su propio grupo comparado con el grupo vecino "
            "(1 = perfecto, 0 = grupos traslapados). Con k = 2 o 3 se mezclan perfiles con necesidades distintas; "
            f"con k > {k_opt} la silueta cae porque se parten grupos naturales. Por eso se elige **k = {k_opt}**, que "
            "además da un número manejable de programas de apoyo para la Coordinación."
        )
        k_exp = st.slider("Explora otro k (solo para comparar)", 2, 8, k_opt)
        if k_exp != k_opt:
            st.info(f"Con k = {k_exp} la silueta es {siluetas[k_exp]:.2f}, menor que con k = {k_opt}.")

    st.subheader("Perfil de cada segmento")
    perfil = limpio.groupby("segmento")[VARS_KMEANS].mean()
    perfil.insert(0, "alumnos", limpio.segmento.value_counts())
    perfil["% que trabaja"] = limpio.groupby("segmento").trabaja.apply(lambda x: (x == "Sí").mean() * 100)
    perfil = perfil.sort_values("promedio", ascending=False)
    st.dataframe(perfil.round(1).rename(columns=NOMBRES), width="stretch")

    zprof = pd.DataFrame(Z, columns=VARS_KMEANS).assign(segmento=limpio.segmento.values) \
        .groupby("segmento").mean().loc[perfil.index]
    fig = px.imshow(zprof.rename(columns={c: NOMBRES[c].split(" (")[0] for c in VARS_KMEANS}),
                    color_continuous_scale="RdBu", zmin=-1.6, zmax=1.6, text_auto=".1f", aspect="auto",
                    labels=dict(color="z (desv. de la media)"))
    fig.update_layout(title="¿En qué se distingue cada segmento? (azul = arriba de la media, rojo = abajo)",
                      height=330, margin=dict(t=50))
    st.plotly_chart(fig, width="stretch")

    st.subheader("Segmentos y acción propuesta")
    descr = {
        "Constantes de alto rendimiento": "Estudian mucho, casi no faltan, duermen bien y no trabajan. Su promedio es el más alto.",
        "Estudian y trabajan": "Trabajan más de 20 h por semana; estudian y duermen menos, pero mantienen buena asistencia. Aprueban, aunque con menos margen.",
        "Desvelados con potencial": "Asisten y estudian lo normal, pero duermen menos de 5 h. El cansancio les resta puntos que podrían recuperar.",
        "En riesgo académico": "Baja asistencia y muy pocas horas de estudio. Aquí se concentran los promedios reprobatorios y los abandonos.",
    }
    cols = st.columns(len(perfil))
    for col, seg in zip(cols, perfil.index):
        with col:
            st.markdown(f"<div style='border-top:6px solid {COLOR_SEG.get(seg, GRIS)};padding-top:6px'>"
                        f"<b>{seg}</b><br><span style='font-size:0.9em'>{int(perfil.loc[seg, 'alumnos'])} alumnos · "
                        f"promedio {perfil.loc[seg, 'promedio']:.1f}</span></div>", unsafe_allow_html=True)
            st.caption(descr.get(seg, ""))
            st.markdown("**Acción:** " + ACCIONES.get(seg, "Seguimiento general."))

    fig = px.scatter(limpio, x="horas_estudio", y="promedio", color="segmento", symbol="segmento",
                     color_discrete_map=COLOR_SEG, template=PLANTILLA, opacity=.75,
                     hover_data=["id_alumno", "asistencia", "horas_sueno", "horas_trabajo"],
                     labels={"horas_estudio": NOMBRES["horas_estudio"], "promedio": NOMBRES["promedio"]},
                     title="Alumnos por segmento")
    fig.update_traces(marker=dict(size=9, line=dict(color="white", width=1)))
    fig.update_layout(legend=dict(orientation="h", y=-0.2, title=None))
    st.plotly_chart(fig, width="stretch")

# =============================================================================
# 6. CONCLUSIÓN Y RECOMENDACIÓN
# =============================================================================
with t6:
    st.subheader("La historia en cuatro pasos")
    st.markdown(
        f"1. **El problema.** {pct_riesgo:.1f} % de los alumnos seleccionados tiene promedio reprobatorio y "
        f"{len(atip)} casos atípicos son abandonos silenciosos (asistencia ≈ 40 %).\n"
        f"2. **Lo que pesa.** Las horas de estudio (r = {r_est:.2f}) y la asistencia son los factores más asociados al promedio; "
        f"esta relación **solo apareció después de limpiar** los errores de captura.\n"
        f"3. **A quién afecta más.** Quien trabaja obtiene {brecha:.1f} puntos menos en promedio (diferencia significativa, "
        "prueba t), pero no necesariamente reprueba.\n"
        f"4. **Quiénes son.** K-means encontró {k_opt} perfiles claros (silueta {siluetas[k_opt]:.2f}), cada uno con una necesidad distinta."
    )
    orden_seg = ["En riesgo académico", "Desvelados con potencial", "Estudian y trabajan", "Constantes de alto rendimiento"]
    cnt = limpio.segmento.value_counts().reindex(orden_seg).dropna().reset_index()
    cnt.columns = ["Segmento", "Alumnos"]
    cnt["Segmento"] = [f"{i}. {n}" for i, n in enumerate(cnt.Segmento, 1)]
    mapa_prio = {f"{i}. {n}": COLOR_SEG[n] for i, n in enumerate(orden_seg, 1)}
    fig = px.bar(cnt, x="Alumnos", y="Segmento", color="Segmento", orientation="h", text="Alumnos",
                 color_discrete_map=mapa_prio, template=PLANTILLA, title="Orden de atención propuesto (1 = primero)")
    fig.update_layout(showlegend=False, height=300, margin=dict(t=50),
                      yaxis=dict(title=None, categoryorder="array", categoryarray=list(cnt.Segmento)[::-1]))
    st.plotly_chart(fig, width="stretch")

    st.success(
        "### ✅ Recomendación a la Coordinación de Tutorías\n"
        f"**Asignar las horas de tutor primero a los {int(limpio.segmento.eq('En riesgo académico').sum())} alumnos del "
        "segmento *En riesgo académico*** con tutoría individual semanal y alerta temprana cuando su asistencia baje de 80 %. "
        "En segundo lugar, atender a los *Desvelados con potencial* con un taller grupal (bajo costo, alto retorno), y a "
        "quienes *Estudian y trabajan* con asesorías en línea y horarios compactos. Los *Constantes de alto rendimiento* "
        "se suman como mentores pares, lo que **multiplica las horas de apoyo sin costo adicional**.\n\n"
        "**Meta de seguimiento:** bajar el porcentaje de promedios reprobatorios por debajo de 10 % y subir la asistencia "
        "del segmento en riesgo a 80 % en el siguiente semestre; repetir este análisis con datos reales para medir el efecto."
    )
    st.caption("⚠️ Los resultados provienen de datos simulados y muestran asociaciones, no causas. Antes de aplicar la "
               "política con alumnos reales se debe seguir el protocolo ético de la pestaña ①.")

st.divider()
st.caption("Proyecto final · INC-2505 Análisis y Exploración de Datos · TecNM Campus Cuautla · "
           "Lesly Vara Osorio · Docente: Arístides Caballero Alfaro · Datos simulados con fines académicos")
