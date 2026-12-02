# =========================================================
# WildGuard-Fauna · App web (Gradio)
# Ejecutar desde la raíz del repositorio:  python app.py
# =========================================================
import os
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import gymnasium as gym
from gymnasium import spaces
import tensorflow as tf
import gradio as gr

warnings.filterwarnings("ignore")
SEED = 42
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)

BASE = Path(__file__).resolve().parent
MODELS_DIR, PROCESSED_DIR = BASE / "models", BASE / "processed_data"

CLASSES = ["cane", "cavallo", "elefante", "farfalla", "gallina", "gatto", "mucca", "pecora", "ragno", "scoiattolo"]
ES = {"cane": "perro", "cavallo": "caballo", "elefante": "elefante", "farfalla": "mariposa", "gallina": "gallina",
      "gatto": "gato", "mucca": "vaca", "pecora": "oveja", "ragno": "araña", "scoiattolo": "ardilla"}
IMG = 128
UMBRAL_CONF = 0.70

# ---------------------------------------------------------
# 1. Archivos necesarios
# ---------------------------------------------------------
requeridos = [MODELS_DIR / "wildguard_cnn_final.keras", MODELS_DIR / "q_table_sarsa_A.npy",
              MODELS_DIR / "q_table_sarsa_B.npy", MODELS_DIR / "cnn_pool_test.npz", PROCESSED_DIR / "test_split.csv"]
faltan = [str(p.relative_to(BASE)) for p in requeridos if not p.exists()]
if faltan:
    raise SystemExit("Faltan archivos para la app:\n  " + "\n  ".join(faltan) +
                     "\n(cnn_pool_test.npz se genera en el notebook principal; véase el README)")

cnn = tf.keras.models.load_model(MODELS_DIR / "wildguard_cnn_final.keras")
y_test = pd.read_csv(PROCESSED_DIR / "test_split.csv")["label"].values.astype("int64")
_c = np.load(MODELS_DIR / "cnn_pool_test.npz")
POOL_PRED, POOL_CONF = _c["pred"].astype("int64"), _c["conf"].astype("float32")
assert len(POOL_PRED) == len(y_test) and (_c["y"] == y_test).all(), "cnn_pool_test.npz no coincide con test_split.csv"
QA = np.load(MODELS_DIR / "q_table_sarsa_A.npy")
QB = np.load(MODELS_DIR / "q_table_sarsa_B.npy")
POLITICAS = {"Aleatoria": None, "SARSA A (γ=0.95)": QA, "SARSA B (γ=0.99)": QB}

# ---------------------------------------------------------
# 2. Identificación de especies (CNN) + Grad-CAM
# ---------------------------------------------------------
def preparar_gradcam(modelo):
    """Parte el modelo en: entrada -> mapa de características y mapa -> predicción."""
    idx_gap = next(i for i, l in enumerate(modelo.layers) if isinstance(l, tf.keras.layers.GlobalAveragePooling2D))
    capa_objetivo = modelo.layers[idx_gap - 1]
    try:
        tensor_salida = capa_objetivo._inbound_nodes[0].output_tensors[0]
    except (AttributeError, IndexError):
        tensor_salida = capa_objetivo.output
    feat = tf.keras.Model(inputs=modelo.inputs, outputs=tensor_salida)
    entrada = tf.keras.Input(shape=feat.output_shape[1:])
    h = entrada
    for l in modelo.layers[idx_gap:]:
        h = l(h)
    return feat, tf.keras.Model(entrada, h)

try:
    FEAT_MODEL, CLS_MODEL = preparar_gradcam(cnn)
except Exception as e:                      # Grad-CAM es un extra: si falla, la app sigue funcionando
    FEAT_MODEL = CLS_MODEL = None
    print("Grad-CAM no disponible:", type(e).__name__, e)

def gradcam(x, pred_idx):
    xt = tf.convert_to_tensor(x[None, ...], dtype=tf.float32)
    with tf.GradientTape() as tape:
        conv = FEAT_MODEL(xt, training=False)
        tape.watch(conv)
        score = CLS_MODEL(conv, training=False)[:, pred_idx]
    grads = tape.gradient(score, conv)
    pesos = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv * pesos[:, None, None, :], axis=-1))[0]
    cam = (cam / (tf.reduce_max(cam) + 1e-8)).numpy()
    return cv2.resize(cam, (IMG, IMG))

def identificar(imagen, mostrar_gradcam):
    if imagen is None:
        return None, None, "Sube una foto para identificar la especie."
    x = np.asarray(imagen.convert("RGB").resize((IMG, IMG)), dtype="float32") / 255.0
    probs = cnn.predict(x[None, ...], verbose=0)[0]
    orden = np.argsort(probs)[::-1]
    top = {ES[CLASSES[i]]: float(probs[i]) for i in orden[:3]}
    mejor, conf = ES[CLASSES[orden[0]]], float(probs[orden[0]])
    if conf >= UMBRAL_CONF:
        msg = f"**{mejor.capitalize()}** con {conf:.1%} de confianza. El dron lo registraría como avistamiento confiable."
    else:
        msg = (f"**{mejor.capitalize()}** con solo {conf:.1%} de confianza (< {UMBRAL_CONF:.0%}). "
               "El dron lo registraría como avistamiento de baja confianza.")
    cam_img = None
    if mostrar_gradcam and FEAT_MODEL is not None:
        cam = gradcam(x, int(orden[0]))
        color = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB) / 255.0
        cam_img = (np.clip(0.6 * x + 0.4 * color, 0, 1) * 255).astype("uint8")
    return top, cam_img, msg

# ---------------------------------------------------------
# 3. Entorno del dron (idéntico al del notebook) y pool de predicciones de la CNN
# ---------------------------------------------------------
class CNNPool:
    """Cada 'foto' del dron es una imagen de test de la especie presente en la celda, ya clasificada por la CNN."""
    def __init__(self, pred, conf, y, class_names):
        self.pred, self.conf, self.y, self.class_names = pred, conf, np.asarray(y), list(class_names)
        self.idx_por_clase = {c: np.flatnonzero(self.y == i) for i, c in enumerate(self.class_names)}
        self.simulated = False

    def tomar_foto_aleatoria(self, clase_real, rng):
        j = int(rng.choice(self.idx_por_clase[clase_real]))
        p = int(self.pred[j])
        return {"clase_real": clase_real, "especie_predicha": self.class_names[p], "confianza": float(self.conf[j]),
                "acierto": p == int(self.y[j]), "idx_test": j}

POOL = CNNPool(POOL_PRED, POOL_CONF, y_test, CLASSES)

class WildGuardEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, usar_cnn=True, max_steps=200, clasificador=None):
        super().__init__()
        self.grid_size = 10
        self.max_steps = max_steps
        self.usar_cnn = usar_cnn
        self.action_space = spaces.Discrete(6)  # 0-3 mover, 4 foto, 5 recargar
        self.mapa = [
            ["F","H","F","F","F","R","R","P","P","P"], ["F","F","F","F","F","R","R","P","P","P"],
            ["F","F","F","F","F","R","P","P","P","P"], ["F","F","F","F","F","R","P","P","P","P"],
            ["F","F","F","F","F","R","P","P","P","P"], ["F","F","F","F","R","R","R","P","P","P"],
            ["F","F","F","F","F","R","P","P","P","P"], ["F","F","F","F","F","R","P","P","P","P"],
            ["F","F","F","F","F","R","P","P","P","P"], ["F","F","F","F","R","R","R","P","H","P"],
        ]
        self.fauna_por_zona = {
            "F": ["scoiattolo", "ragno", "farfalla", "gatto", "cane"],
            "P": ["cavallo", "mucca", "pecora", "gallina", "elefante"],
            "R": ["elefante", "cavallo", "farfalla", "cane"],
        }
        self.observation_space = spaces.Box(low=np.array([0,0,0,0,0], dtype=np.float32),
                                            high=np.array([9,9,100,3,10], dtype=np.float32), dtype=np.float32)
        if usar_cnn and not hasattr(clasificador, "tomar_foto_aleatoria"):
            raise TypeError("usar_cnn=True requiere un clasificador con tomar_foto_aleatoria")
        self.clasificador = clasificador
        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.agent_pos = np.array([0, 1], dtype=int)
        self.battery = 100
        self.last_detected_class = 0
        self.steps = 0
        self.celdas_fotografiadas = set()
        return self._get_obs(), {}

    def step(self, action):
        self.steps += 1
        self.battery = max(0, self.battery - 2)
        if action == 0 and self.agent_pos[0] > 0: self.agent_pos[0] -= 1
        elif action == 1 and self.agent_pos[0] < self.grid_size - 1: self.agent_pos[0] += 1
        elif action == 2 and self.agent_pos[1] > 0: self.agent_pos[1] -= 1
        elif action == 3 and self.agent_pos[1] < self.grid_size - 1: self.agent_pos[1] += 1

        terreno = self.mapa[self.agent_pos[0]][self.agent_pos[1]]
        reward = -1
        info = {"terreno": terreno}
        if terreno == "R": reward -= 2

        if action == 4:
            pos = (int(self.agent_pos[0]), int(self.agent_pos[1]))
            if terreno == "H":
                reward -= 5; info["evento"] = "sin_fauna_en_base"
            elif pos in self.celdas_fotografiadas:
                reward -= 2; info["evento"] = "celda_ya_fotografiada"
            else:
                self.celdas_fotografiadas.add(pos)
                especie_real = str(self.np_random.choice(self.fauna_por_zona[terreno]))
                if self.usar_cnn:
                    foto = self.clasificador.tomar_foto_aleatoria(especie_real, self.np_random)
                    self.last_detected_class = self.clasificador.class_names.index(foto["especie_predicha"]) + 1
                    if foto["acierto"] and foto["confianza"] >= 0.70:
                        reward += 15; info["evento"] = "foto_correcta"
                    elif foto["acierto"]:
                        reward += 8;  info["evento"] = "foto_baja_confianza"
                    else:
                        reward -= 3;  info["evento"] = "foto_error_cnn"
                    info.update(foto)
                else:
                    reward += 15; info["evento"] = "foto_correcta"
        elif action == 5:
            if terreno == "H":
                if self.battery <= 50: reward += 35; info["evento"] = "recarga_util"
                else:                  reward -= 2;  info["evento"] = "recarga_innecesaria"
                self.battery = 100
            else:
                reward -= 5; info["evento"] = "recarga_fallida"

        terminated = self.battery <= 0
        if terminated:
            reward -= 100; info["evento"] = "bateria_agotada"
        truncated = self.steps >= self.max_steps
        return self._get_obs(), reward, terminated, truncated, info

    def _get_obs(self):
        terreno = self.mapa[self.agent_pos[0]][self.agent_pos[1]]
        mapping = {"F": 0, "R": 1, "P": 2, "H": 3}
        return np.array([self.agent_pos[0], self.agent_pos[1], self.battery,
                         mapping.get(terreno, 0), self.last_detected_class], dtype=np.float32)

def obtener_estado(obs, env):
    x, y, bat = int(obs[0]), int(obs[1]), int(obs[2])
    nivel = 0 if bat <= 20 else 1 if bat <= 40 else 2 if bat <= 50 else 3 if bat <= 75 else 4
    return (x, y, nivel, 1 if (x, y) in env.celdas_fotografiadas else 0)

def elegir_accion(Q, estado, epsilon, rng):
    if rng.random() < epsilon: return int(rng.integers(0, 6))
    valores = Q[estado]
    mejores = np.flatnonzero(np.isclose(valores, np.max(valores)))
    return int(rng.choice(mejores))

# ---------------------------------------------------------
# 4. Patrullaje y mapa de avistamientos
# ---------------------------------------------------------
COLOR_TERRENO = {"F": [0.22, 0.56, 0.34], "R": [0.26, 0.56, 0.84], "P": [0.85, 0.80, 0.45], "H": [0.88, 0.34, 0.25]}
MAPA = WildGuardEnv(usar_cnn=False).mapa
GRID_RGB = np.array([[COLOR_TERRENO[t] for t in fila] for fila in MAPA])
CELDA = lambda p: f"{'ABCDEFGHIJ'[p[1]]}{p[0] + 1}"

def correr_episodio(Q, seed, max_steps):
    """Un patrullaje. Q=None -> agente aleatorio; si no, política greedy de la tabla Q."""
    env = WildGuardEnv(usar_cnn=True, max_steps=max_steps, clasificador=POOL)
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    estado = obtener_estado(obs, env)
    tray, fotos, total, done, agotada, recargas = [(int(obs[0]), int(obs[1]))], [], 0.0, False, False, 0
    while not done:
        accion = int(rng.integers(0, 6)) if Q is None else elegir_accion(Q, estado, 0.0, rng)
        obs, reward, terminated, truncated, info = env.step(accion)
        done = terminated or truncated
        estado = obtener_estado(obs, env)
        total += reward
        agotada = agotada or info.get("evento") == "bateria_agotada"
        recargas += info.get("evento") == "recarga_util"
        tray.append((int(obs[0]), int(obs[1])))
        if "especie_predicha" in info:
            fotos.append({"paso": env.steps, "pos": tray[-1], "terreno": info["terreno"], "real": info["clase_real"],
                          "predicha": info["especie_predicha"], "confianza": info["confianza"], "acierto": info["acierto"]})
    return {"trayectoria": tray, "fotos": fotos, "retorno": total, "pasos": env.steps,
            "bateria_agotada": agotada, "recargas": recargas}

def dibujar_mapa(ax, tray, fotos, titulo):
    ax.imshow(GRID_RGB)
    ax.plot([p[1] for p in tray], [p[0] for p in tray], color="white", lw=1.8)
    ax.scatter(tray[0][1], tray[0][0], c="black", s=90, marker="s", zorder=3)
    ax.scatter(tray[-1][1], tray[-1][0], c="red", s=90, marker="o", zorder=3)
    for f in fotos:
        ax.text(f["pos"][1], f["pos"][0], ES[f["predicha"]][:3], ha="center", va="center", fontsize=7,
                fontweight="bold", zorder=4,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="green" if f["acierto"] else "red", lw=1.5, alpha=0.9))
    ax.set_xticks(range(10)); ax.set_xticklabels(list("ABCDEFGHIJ"))
    ax.set_yticks(range(10)); ax.set_yticklabels(range(1, 11))
    ax.set_title(titulo, fontsize=10)
    ax.legend(handles=[Patch(color=COLOR_TERRENO["F"], label="Bosque"), Patch(color=COLOR_TERRENO["R"], label="Río"),
                       Patch(color=COLOR_TERRENO["P"], label="Pradera"), Patch(color=COLOR_TERRENO["H"], label="Base")],
              loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=4, fontsize=8)

def fig_a_array(fig):
    fig.canvas.draw()
    arr = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return arr

def patrullar(nombre_politica, semilla, pasos):
    ep = correr_episodio(POLITICAS[nombre_politica], int(semilla), int(pasos))
    fig, ax = plt.subplots(figsize=(6.5, 6.9))
    dibujar_mapa(ax, ep["trayectoria"], ep["fotos"], f"Mapa de avistamientos - {nombre_politica}\n(borde verde: acierto de la CNN | rojo: error)")
    fig.tight_layout()
    mapa_img = fig_a_array(fig)

    df = pd.DataFrame(ep["fotos"])
    if len(df):
        bit = pd.DataFrame({"paso": df["paso"], "celda": df["pos"].map(CELDA), "terreno": df["terreno"],
                            "especie real": df["real"].map(ES), "identificada por la CNN": df["predicha"].map(ES),
                            "confianza": df["confianza"].round(3), "acierto": df["acierto"]})
        especies = bit["identificada por la CNN"].value_counts().to_dict()
        aciertos = int(df["acierto"].sum())
    else:
        bit = pd.DataFrame(columns=["paso", "celda", "terreno", "especie real", "identificada por la CNN", "confianza", "acierto"])
        especies, aciertos = {}, 0
    estado = "se quedó sin batería" if ep["bateria_agotada"] else "terminó con batería"
    resumen = (f"**{nombre_politica}** · {ep['pasos']} pasos · recompensa **{ep['retorno']:.1f}** · el dron {estado} · "
               f"recargas útiles: {ep['recargas']} · fotos: {len(df)} (aciertos de la CNN: {aciertos}/{len(df)})\n\n"
               f"**Especies identificadas:** {especies if especies else 'ninguna'}")
    return mapa_img, bit, resumen

def comparar(episodios):
    episodios = int(episodios)
    filas = []
    for nombre, Q in POLITICAS.items():
        res = [correr_episodio(Q, SEED + ep, 200) for ep in range(episodios)]
        ret = np.array([r["retorno"] for r in res])
        filas.append({"política": nombre, "retorno medio": round(float(ret.mean()), 2),
                      "desv. estándar": round(float(ret.std()), 2),
                      "% batería agotada": round(100 * float(np.mean([r["bateria_agotada"] for r in res])), 1),
                      "fotos medias": round(float(np.mean([len(r["fotos"]) for r in res])), 2),
                      "recargas útiles": round(float(np.mean([r["recargas"] for r in res])), 2)})
    df = pd.DataFrame(filas)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.bar(df["política"], df["retorno medio"], yerr=df["desv. estándar"], capsize=4, color=["gray", "steelblue", "darkblue"])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel(f"Recompensa media ({episodios} episodios)"); ax.set_title("Política aprendida vs. agente aleatorio")
    fig.tight_layout()
    return fig_a_array(fig), df

# ---------------------------------------------------------
# 5. Interfaz
# ---------------------------------------------------------
with gr.Blocks(title="WildGuard-Fauna") as demo:
    gr.Markdown("# 🦅 WildGuard-Fauna\nDron de conservación para identificar fauna silvestre · "
                "CNN (EfficientNetB0) + agente de refuerzo SARSA · Fundamentos de IA, UTL")

    with gr.Tab("1 · Identificar especie"):
        gr.Markdown("Sube una foto de un animal. La CNN dice qué especie es (las 10 de Animals-10: perro, caballo, elefante, "
                    "mariposa, gallina, gato, vaca, oveja, araña y ardilla) y con qué confianza.")
        with gr.Row():
            with gr.Column():
                entrada = gr.Image(type="pil", label="Foto del dron")
                chk = gr.Checkbox(value=True, label="Mostrar Grad-CAM (dónde se fija la red)")
                btn_id = gr.Button("Identificar", variant="primary")
            with gr.Column():
                salida_top = gr.Label(num_top_classes=3, label="Top 3")
                salida_msg = gr.Markdown()
                salida_cam = gr.Image(label="Grad-CAM", interactive=False)
        btn_id.click(identificar, [entrada, chk], [salida_top, salida_cam, salida_msg])

    with gr.Tab("2 · Patrullaje del dron"):
        gr.Markdown("El dron recorre la reserva de 10 × 10 celdas, fotografía la fauna y la CNN la identifica. "
                    "Compara cómo patrulla cada política con la misma semilla.")
        with gr.Row():
            pol = gr.Radio(list(POLITICAS), value="SARSA B (γ=0.99)", label="Política")
            sem = gr.Number(value=SEED, precision=0, label="Semilla")
            pas = gr.Slider(50, 300, value=200, step=10, label="Pasos máximos")
        btn_pat = gr.Button("Patrullar", variant="primary")
        res_pat = gr.Markdown()
        with gr.Row():
            img_mapa = gr.Image(label="Mapa de avistamientos", interactive=False)
            tabla_pat = gr.Dataframe(label="Bitácora de avistamientos")
        btn_pat.click(patrullar, [pol, sem, pas], [img_mapa, tabla_pat, res_pat])

    with gr.Tab("3 · Comparar políticas"):
        gr.Markdown("Evalúa las tres políticas sobre varios episodios de 200 pasos (con la CNN real).")
        n_ep = gr.Slider(10, 100, value=100, step=10, label="Episodios por política")
        btn_cmp = gr.Button("Comparar", variant="primary")
        with gr.Row():
            img_cmp = gr.Image(label="Retorno medio", interactive=False)
            tabla_cmp = gr.Dataframe(label="Resultados")
        btn_cmp.click(comparar, [n_ep], [img_cmp, tabla_cmp])

if __name__ == "__main__":
    demo.launch()       # para un enlace público temporal: demo.launch(share=True)