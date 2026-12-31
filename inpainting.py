"""
Proiect Metode Numerice - Reconstructia imaginilor (Image Inpainting)
Partea 2: metoda SVD, metricile de eroare si interfata grafica
 
Instalare:  pip install -U streamlit streamlit-drawable-canvas numpy pillow matplotlib
Pornire:    streamlit run inpainting.py
 
Partea 1 (Jacobi, Gauss-Seidel, SOR) este facuta de coleg: fisierul lui,
laplace_inpainting.py, se pune in acelasi folder cu acesta.
 
Toate metodele respecta acelasi "contract":
    img  : numpy array (H, W, 3), valori float intre 0 si 255
    mask : numpy array (H, W), 1 = pixel de reconstruit, 0 = pixel cunoscut
    returneaza (imaginea_reconstruita, lista_erori_per_iteratie)
"""
import io
import time
 
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas
 
# Partea 1, facuta de coleg. Daca fisierul lui lipseste, merge doar metoda SVD.
try:
    import laplace_inpainting as partea1
except ImportError:
    partea1 = None
 
# Numele functiei din Partea 1 pentru fiecare metoda din interfata
FUNCTII_PARTEA_1 = {
    "Jacobi": "inpaint_jacobi",
    "Gauss-Seidel": "inpaint_gauss_seidel",
    "SOR": "inpaint_sor",
}
 
 
# ============================================================
# 1. FUNCTII AJUTATOARE
# ============================================================
def initializare(img, mask):
    """Pune in pixelii lipsa media pixelilor cunoscuti, pe fiecare canal."""
    X = np.array(img, dtype=float)      # copie, ca sa nu modificam originalul
    lipsa = np.asarray(mask) > 0        # True = pixel de reconstruit
    if lipsa.all():
        raise ValueError("Masca acopera toata imaginea, nu exista pixeli cunoscuti.")
    for c in range(3):
        X[lipsa, c] = X[~lipsa, c].mean()
    return X, lipsa
 
 
def eroare_iteratie(nou, vechi):
    """RMSE intre doua iteratii, impartit la 255 (aceeasi scara ca in Partea 1)."""
    return np.sqrt(np.mean((nou - vechi) ** 2)) / 255
 
 
# ============================================================
# 2. SVD ITERATIV (Curs VI - DVS, aplicatia "matrix completion")
# ============================================================
def inpaint_svd(img, mask, k=15, max_iter=30, tol=1e-4):
    X, lipsa = initializare(img, mask)
    errors = []
    if not lipsa.any():
        return X, errors
 
    for it in range(max_iter):
        # Rangul creste treptat de la 1 la k, in primele 80% din iteratii.
        # Daca am pastra k valori de la inceput, pata uniforma pusa la initializare
        # (care are si ea rang 1) ar fi pastrata si zona ar ramane gri.
        rang = min(k, 1 + int(it * k / (0.8 * max_iter)))
 
        vechi = X[lipsa]                # valorile de la iteratia anterioara
 
        for c in range(3):              # canalele R, G, B
            # A = U * Sigma * V^T, valorile singulare sunt ordonate descrescator
            U, s, Vt = np.linalg.svd(X[:, :, c], full_matrices=False)
 
            # Pastram primele "rang" valori singulare: A_k = U_k * Sigma_k * V_k^T
            A_k = U[:, :rang] @ np.diag(s[:rang]) @ Vt[:rang, :]
 
            # Pasul cheie: schimbam doar pixelii lipsa, restul raman originali
            X[lipsa, c] = A_k[lipsa]
 
        errors.append(eroare_iteratie(X[lipsa], vechi))
        if rang == k and errors[-1] < tol:
            break
 
    return X, errors
 
 
# ============================================================
# 3. METRICI DE COMPARATIE
# ============================================================
def rmse(original, reconstruit):
    """Radacina din media patratelor diferentelor (mai mic = mai bine)."""
    return np.sqrt(np.mean((original - reconstruit) ** 2))
 
 
def psnr(original, reconstruit):
    """20 * log10(255 / RMSE), in dB (mai mare = mai bine)."""
    e = rmse(original, reconstruit)
    if e == 0:
        return float("inf")             # imagini identice
    return 20 * np.log10(255 / e)
 
 
# ============================================================
# 4. INTERFATA GRAFICA (Streamlit)
# ============================================================
def main():
    st.set_page_config(page_title="Reconstrucția imaginilor", layout="wide")
    st.title("Reconstrucția imaginilor (Image Inpainting)")
 
    # ---------- Meniul din stanga ----------
    with st.sidebar:
        fisier = st.file_uploader("Imagine (.png / .jpg)", type=["png", "jpg", "jpeg"])
        dim_max = st.slider("Dimensiune maximă de lucru (px)", 200, 600, 400, 50)
 
        unealta = st.radio("Unealtă de desen", ["Pensulă", "Dreptunghi"], horizontal=True)
        grosime = st.slider("Grosime pensulă", 5, 60, 20)
 
        metoda = st.selectbox("Metodă", ["SVD", "Jacobi", "Gauss-Seidel", "SOR"])
        if metoda == "SVD":
            k = st.slider("k (valori singulare păstrate)", 5, 50, 15)
            max_iter = st.slider("Număr maxim de iterații", 5, 200, 30, 5)
        else:
            max_iter = st.slider("Număr maxim de iterații", 50, 3000, 500, 50)
        tol = st.select_slider("Toleranță", [1e-6, 1e-5, 1e-4, 1e-3, 1e-2], value=1e-4,
                               format_func=lambda t: f"{t:.0e}")
 
        are_referinta = st.checkbox(
            "Imaginea încărcată este referința (calculează RMSE / PSNR)", value=True,
            help="Debifează când ștergi un obiect real: atunci nu știm cum arată fundalul din spate.")
 
    if metoda == "SVD":
        functie = inpaint_svd
    else:                               # None daca functia nu exista inca in Partea 1
        functie = getattr(partea1, FUNCTII_PARTEA_1[metoda], None)
    if functie is None:
        st.warning(f"Metoda {metoda} nu este disponibilă: funcția {FUNCTII_PARTEA_1[metoda]} "
                   "lipsește din laplace_inpainting.py (Partea 1).")
 
    if fisier is None:
        st.info("Încarcă o imagine din meniul din stânga.")
        return
 
    # ---------- Imaginea si masca ----------
    poza = Image.open(fisier).convert("RGB")
    poza.thumbnail((dim_max, dim_max))  # micsoreaza pastrand proportiile
    W, H = poza.size
    img = np.array(poza, dtype=float)
 
    # La o imagine noua (sau alta dimensiune) stergem rezultatul vechi
    id_poza = f"{fisier.file_id}_{W}x{H}"
    if st.session_state.get("id_poza") != id_poza:
        st.session_state["id_poza"] = id_poza
        st.session_state["rezultat"] = None
 
    st.subheader("Desenează peste zona pe care vrei să o ștergi")
    canvas = st_canvas(
        fill_color="red",
        stroke_color="red",
        stroke_width=grosime if unealta == "Pensulă" else 1,
        background_image=poza,
        width=W,
        height=H,
        drawing_mode="freedraw" if unealta == "Pensulă" else "rect",
        return_image_data=True,         # fara asta nu primim desenul inapoi
        key=f"canvas_{id_poza}",
    )
 
    mask = np.zeros((H, W), dtype=int)
    if canvas.image_data is not None:
        desen = Image.fromarray(canvas.image_data).resize((W, H), Image.Resampling.NEAREST)
        mask[np.array(desen)[:, :, 3] > 0] = 1   # unde am desenat, alpha > 0
    st.caption(f"Pixeli de reconstruit: {mask.sum()} ({100 * mask.mean():.1f}% din imagine)")
 
    # ---------- Rularea metodei alese ----------
    if st.button("Reconstruiește", type="primary", disabled=functie is None):
        if mask.sum() == 0:
            st.warning("Marchează mai întâi o zonă pe imagine.")
        elif mask.sum() == mask.size:
            st.warning("Ai marcat toată imaginea. Lasă și pixeli cunoscuți.")
        else:
            with st.spinner(f"Rulez {metoda}..."):
                start = time.perf_counter()
                if metoda == "SVD":
                    rez, erori = functie(img, mask, k=k, max_iter=max_iter, tol=tol)
                else:
                    rez, erori = functie(img, mask, max_iter=max_iter, tol=tol)
                timp = time.perf_counter() - start
 
            # Pastram rezultatul, pentru ca Streamlit reruleaza tot scriptul la fiecare click
            st.session_state["rezultat"] = {
                "metoda": metoda, "img": np.clip(rez, 0, 255), "erori": erori,
                "timp": timp, "la_limita": len(erori) >= max_iter,
            }
 
    # ---------- Afisarea rezultatelor ----------
    r = st.session_state["rezultat"]
    if r is None:
        return
 
    st.subheader(f"Rezultat: {r['metoda']}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Timp de execuție", f"{r['timp']:.3f} s")
    c2.metric("Iterații", len(r["erori"]))
    if are_referinta:
        c3.metric("RMSE", f"{rmse(img, r['img']):.2f}")
        c4.metric("PSNR", f"{psnr(img, r['img']):.2f} dB")
    if r["la_limita"]:
        st.caption("S-a oprit la numărul maxim de iterații.")
 
    final = np.round(r["img"]).astype(np.uint8)
    stanga, dreapta = st.columns(2)
    stanga.image(poza, caption="Înainte", width="stretch")
    dreapta.image(final, caption="După", width="stretch")
 
    png = io.BytesIO()
    Image.fromarray(final).save(png, format="PNG")
    st.download_button("Descarcă imaginea", png.getvalue(), "reconstruita.png", "image/png")
 
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.semilogy(range(1, len(r["erori"]) + 1), r["erori"], marker=".")
    ax.set_xlabel("Iterația")
    ax.set_ylabel("Eroarea (scară log)")
    ax.set_title(f"Convergența metodei {r['metoda']}")
    ax.grid(True, alpha=0.4)
    st.pyplot(fig)
    plt.close(fig)
 
 
if __name__ == "__main__":
    main()
 