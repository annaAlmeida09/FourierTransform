import numpy as np
import matplotlib.pyplot as plt

def rect(u):
    """
    Função retangular:
    rect(u) = 1,   se |u| < 1/2
            = 1/2, se |u| = 1/2
            = 0,   se |u| > 1/2
    """
    return np.where(np.abs(u) < 0.5, 1.0,
                    np.where(np.isclose(np.abs(u), 0.5), 0.5, 0.0))


def sinc_normalizada(u):
    """
    sinc normalizada:
    sinc(u) = sin(pi*u)/(pi*u)
    """
    return np.sinc(u)


# ------------------------------------------------------------
# Pesos de Simpson 1/3 composto
# ------------------------------------------------------------

def pesos_simpson_13(N, h):
    if N % 2 == 0:
        raise ValueError("Para Simpson 1/3 composto, N deve ser ímpar.")

    w = np.ones(N)
    w[1:-1:2] = 4
    w[2:-1:2] = 2

    return (h / 3) * w


# ------------------------------------------------------------
# DFT numérica usando Simpson 1/3 composto
# ------------------------------------------------------------

def dft_simpson(t, x_t, f, bloco=256):
    dt = t[1] - t[0]
    w = pesos_simpson_13(len(t), dt)

    X_f = np.zeros(len(f), dtype=complex)

    for i in range(0, len(f), bloco):
        f_bloco = f[i:i + bloco]

        matriz_exp = np.exp(-1j * 2 * np.pi * np.outer(f_bloco, t))
        X_f[i:i + bloco] = matriz_exp @ (x_t * w)

    return X_f


# ------------------------------------------------------------
# IDFT numérica usando Simpson 1/3 composto
# ------------------------------------------------------------

def idft_simpson(f, X_f, t, bloco=256):
    """
    Calcula numericamente:

    x(t) = integral X(f) exp(+j 2*pi*f*t) df

    usando Simpson 1/3 composto.
    """
    df = f[1] - f[0]
    w = pesos_simpson_13(len(f), df)

    x_t = np.zeros(len(t), dtype=complex)

    for i in range(0, len(t), bloco):
        t_bloco = t[i:i + bloco]

        matriz_exp = np.exp(1j * 2 * np.pi * np.outer(t_bloco, f))
        x_t[i:i + bloco] = matriz_exp @ (X_f * w)

    return x_t


# ============================================================
# Parâmetros da simulação
# ============================================================

# N precisa ser ímpar por causa de Simpson
N = 2001

# Passo no domínio espacial/temporal
dt = 0.02

# Eixo t centralizado em zero
t = (np.arange(N) - N // 2) * dt

# Eixo de frequência associado à FFT
f = np.fft.fftshift(np.fft.fftfreq(N, d=dt))
df = f[1] - f[0]

# Largura da função retangular
a = 2.0


# ============================================================
# Caso 1: rect(t/a) ---> a sinc(a f)
# ============================================================

# Função original no domínio t
x_rect = rect(t / a)

# Transformada analítica
X_sinc_analitica = a * sinc_normalizada(a * f)

# DFT pelo método de Simpson
X_sinc_simpson = dft_simpson(t, x_rect, f)

# DFT usando função consolidada do Python: FFT
X_sinc_fft = dt * np.fft.fftshift(
    np.fft.fft(
        np.fft.ifftshift(x_rect)
    )
)


# ============================================================
# Caso 2: a sinc(a f) ---> rect(t/a)
# ============================================================

# Função no domínio da frequência
X_sinc = a * sinc_normalizada(a * f)

# Inversa analítica
x_rect_analitica = rect(t / a)

# IDFT pelo método de Simpson
x_rect_simpson = idft_simpson(f, X_sinc, t)

# IDFT usando função consolidada do Python: IFFT
x_rect_ifft = (N * df) * np.fft.fftshift(
    np.fft.ifft(
        np.fft.ifftshift(X_sinc)
    )
)


# ============================================================
# Erros numéricos
# ============================================================

erro_sinc_simpson = np.max(np.abs(np.real(X_sinc_simpson) - X_sinc_analitica))
erro_sinc_fft = np.max(np.abs(np.real(X_sinc_fft) - X_sinc_analitica))

erro_rect_simpson = np.max(np.abs(np.real(x_rect_simpson) - x_rect_analitica))
erro_rect_ifft = np.max(np.abs(np.real(x_rect_ifft) - x_rect_analitica))

print("Erros máximos:")
print(f"DFT Simpson  -> sinc: {erro_sinc_simpson:.4e}")
print(f"DFT Python   -> sinc: {erro_sinc_fft:.4e}")
print(f"IDFT Simpson -> rect: {erro_rect_simpson:.4e}")
print(f"IDFT Python  -> rect: {erro_rect_ifft:.4e}")


# ============================================================
# Gráfico 1: comparação das 3 sincs
# ============================================================

janela_f = np.abs(f) <= 5

plt.figure(figsize=(9, 5))

plt.plot(f[janela_f], np.real(X_sinc_simpson[janela_f]),
         label="DFT por Simpson 1/3")

plt.plot(f[janela_f], np.real(X_sinc_fft[janela_f]),
         "--", label="DFT do Python - FFT")

plt.plot(f[janela_f], X_sinc_analitica[janela_f],
         ":", linewidth=3, label="Resultado analítico")

plt.title("Comparação da Transformada: rect(t/a) → a sinc(a f)")
plt.xlabel("Frequência f")
plt.ylabel("Amplitude")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("comparacao_3_sincs.png", dpi=300)
plt.show()


# ============================================================
# Gráfico 2: comparação das 3 rects
# ============================================================

janela_t = np.abs(t) <= 4

plt.figure(figsize=(9, 5))

plt.plot(t[janela_t], np.real(x_rect_simpson[janela_t]),
         label="IDFT por Simpson 1/3")

plt.plot(t[janela_t], np.real(x_rect_ifft[janela_t]),
         "--", label="IDFT do Python - IFFT")

plt.plot(t[janela_t], x_rect_analitica[janela_t],
         ":", linewidth=3, label="Resultado analítico")

plt.title("Comparação da Transformada Inversa: a sinc(a f) → rect(t/a)")
plt.xlabel("t")
plt.ylabel("Amplitude")
plt.ylim(-0.25, 1.25)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("comparacao_3_rects.png", dpi=300)
plt.show()



# ============================================================
# Função auxiliar para magnitude e fase
# ============================================================

def magnitude_e_fase(sinal, limiar=1e-3):
    """
    Retorna magnitude e fase do sinal.

    A fase é mascarada nos pontos em que a magnitude é muito baixa,
    pois nesses pontos a fase fica numericamente instável.
    """
    magnitude = np.abs(sinal)
    fase = np.angle(sinal)

    mascara = magnitude < limiar * np.max(magnitude)
    fase_mascarada = fase.copy()
    fase_mascarada[mascara] = np.nan

    return magnitude, fase_mascarada


# ============================================================
# Magnitude e fase da transformada: rect(t/a) -> sinc
# ============================================================

mag_sinc_simpson, fase_sinc_simpson = magnitude_e_fase(X_sinc_simpson)
mag_sinc_fft, fase_sinc_fft = magnitude_e_fase(X_sinc_fft)
mag_sinc_analitica, fase_sinc_analitica = magnitude_e_fase(X_sinc_analitica)


# ----------------------------
# Magnitude das 3 sincs
# ----------------------------

plt.figure(figsize=(9, 5))

plt.plot(f[janela_f], mag_sinc_simpson[janela_f],
         label="Magnitude - DFT por Simpson 1/3")

plt.plot(f[janela_f], mag_sinc_fft[janela_f],
         "--", label="Magnitude - DFT do Python - FFT")

plt.plot(f[janela_f], mag_sinc_analitica[janela_f],
         ":", linewidth=3, label="Magnitude - Analítica")

plt.title("Magnitude da Transformada: rect(t/a) → a sinc(a f)")
plt.xlabel("Frequência f")
plt.ylabel("|X(f)|")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("magnitude_3_sincs.png", dpi=300)
plt.show()


# ----------------------------
# Fase das 3 sincs
# ----------------------------

plt.figure(figsize=(9, 5))

plt.plot(f[janela_f], fase_sinc_simpson[janela_f],
         label="Fase - DFT por Simpson 1/3")

plt.plot(f[janela_f], fase_sinc_fft[janela_f],
         "--", label="Fase - DFT do Python - FFT")

plt.plot(f[janela_f], fase_sinc_analitica[janela_f],
         ":", linewidth=3, label="Fase - Analítica")

plt.title("Fase da Transformada: rect(t/a) → a sinc(a f)")
plt.xlabel("Frequência f")
plt.ylabel("Fase [rad]")
plt.ylim(-3.5, 3.5)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("fase_3_sincs.png", dpi=300)
plt.show()


# ============================================================
# Magnitude e fase da transformada inversa: sinc -> rect
# ============================================================

mag_rect_simpson, fase_rect_simpson = magnitude_e_fase(x_rect_simpson)
mag_rect_ifft, fase_rect_ifft = magnitude_e_fase(x_rect_ifft)
mag_rect_analitica, fase_rect_analitica = magnitude_e_fase(x_rect_analitica)


# ----------------------------
# Magnitude das 3 rects
# ----------------------------

plt.figure(figsize=(9, 5))

plt.plot(t[janela_t], mag_rect_simpson[janela_t],
         label="Magnitude - IDFT por Simpson 1/3")

plt.plot(t[janela_t], mag_rect_ifft[janela_t],
         "--", label="Magnitude - IDFT do Python - IFFT")

plt.plot(t[janela_t], mag_rect_analitica[janela_t],
         ":", linewidth=3, label="Magnitude - Analítica")

plt.title("Magnitude da Transformada Inversa: a sinc(a f) → rect(t/a)")
plt.xlabel("t")
plt.ylabel("|x(t)|")
plt.ylim(-0.25, 1.25)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("magnitude_3_rects.png", dpi=300)
plt.show()


# ----------------------------
# Fase das 3 rects
# ----------------------------

plt.figure(figsize=(9, 5))

plt.plot(t[janela_t], fase_rect_simpson[janela_t],
         label="Fase - IDFT por Simpson 1/3")

plt.plot(t[janela_t], fase_rect_ifft[janela_t],
         "--", label="Fase - IDFT do Python - IFFT")

plt.plot(t[janela_t], fase_rect_analitica[janela_t],
         ":", linewidth=3, label="Fase - Analítica")

plt.title("Fase da Transformada Inversa: a sinc(a f) → rect(t/a)")
plt.xlabel("t")
plt.ylabel("Fase [rad]")
plt.ylim(-3.5, 3.5)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("fase_3_rects.png", dpi=300)
plt.show()