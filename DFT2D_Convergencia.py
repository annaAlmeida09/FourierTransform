import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# Convenção usada:
#
# Transformada 2D:
# F(fx, fy) = integral integral f(x,y)
#             * exp(-j 2*pi*(fx*x + fy*y)) dx dy
#
# Transformada inversa 2D:
# f(x,y) = integral integral F(fx,fy)
#          * exp(+j 2*pi*(fx*x + fy*y)) dfx dfy
#
# Par conhecido:
#
# rect(a x) rect(b y)
#       <---->
# 1/|ab| sinc(fx/a) sinc(fy/b)
#
# No NumPy:
# np.sinc(u) = sin(pi*u)/(pi*u)
# ============================================================


# ------------------------------------------------------------
# Funções base
# ------------------------------------------------------------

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
    """
    Gera os pesos do método de Simpson 1/3 composto.

    Atenção:
    - N precisa ser ímpar.
    - Assim, N-1 será par.
    """
    if N % 2 == 0:
        raise ValueError("Para Simpson 1/3 composto, N deve ser ímpar.")

    w = np.ones(N)
    w[1:-1:2] = 4
    w[2:-1:2] = 2

    return (h / 3) * w


# ------------------------------------------------------------
# DFT 2D usando Simpson 1/3 composto
# ------------------------------------------------------------

def dft2_simpson(x, y, f_xy, fx, fy):
    """
    Calcula numericamente:

    F(fx, fy) = integral integral f(x,y)
                exp(-j 2*pi*(fx*x + fy*y)) dx dy

    usando Simpson 1/3 composto em x e y.
    """
    dx = x[1] - x[0]
    dy = y[1] - y[0]

    wx = pesos_simpson_13(len(x), dx)
    wy = pesos_simpson_13(len(y), dy)

    # Matrizes exponenciais
    Ex = np.exp(-1j * 2 * np.pi * np.outer(fx, x))  # dimensão: Nfx x Nx
    Ey = np.exp(-1j * 2 * np.pi * np.outer(fy, y))  # dimensão: Nfy x Ny

    # Pesos 2D de Simpson
    f_ponderada = f_xy * wy[:, None] * wx[None, :]

    # Integral 2D em forma matricial
    F_fxfy = Ey @ f_ponderada @ Ex.T

    return F_fxfy


# ------------------------------------------------------------
# IDFT 2D usando Simpson 1/3 composto
# ------------------------------------------------------------

def idft2_simpson(fx, fy, F_fxfy, x, y):
    """
    Calcula numericamente:

    f(x,y) = integral integral F(fx,fy)
             exp(+j 2*pi*(fx*x + fy*y)) dfx dfy

    usando Simpson 1/3 composto em fx e fy.
    """
    dfx = fx[1] - fx[0]
    dfy = fy[1] - fy[0]

    wfx = pesos_simpson_13(len(fx), dfx)
    wfy = pesos_simpson_13(len(fy), dfy)

    # Matrizes exponenciais da transformada inversa
    Ex = np.exp(1j * 2 * np.pi * np.outer(x, fx))  # dimensão: Nx x Nfx
    Ey = np.exp(1j * 2 * np.pi * np.outer(y, fy))  # dimensão: Ny x Nfy

    # Pesos 2D de Simpson no domínio da frequência
    F_ponderada = F_fxfy * wfy[:, None] * wfx[None, :]

    # Integral inversa 2D em forma matricial
    f_xy = Ey @ F_ponderada @ Ex.T

    return f_xy


# ------------------------------------------------------------
# Magnitude e fase
# ------------------------------------------------------------

def magnitude_e_fase_2d(sinal, limiar=1e-3):
    """
    Retorna magnitude e fase.

    A fase é mascarada onde a magnitude é muito baixa,
    pois nesses pontos a fase fica numericamente instável.
    """
    magnitude = np.abs(sinal)
    fase = np.angle(sinal)

    fase_mascarada = fase.copy()
    fase_mascarada[magnitude < limiar * np.max(magnitude)] = np.nan

    return magnitude, fase_mascarada


# ============================================================
# Parâmetros da simulação
# ============================================================

# Para Simpson, Nx e Ny precisam ser ímpares
Nx = 201
Ny = 201

dx = 0.04
dy = 0.04

x = (np.arange(Nx) - Nx // 2) * dx
y = (np.arange(Ny) - Ny // 2) * dy

fx = np.fft.fftshift(np.fft.fftfreq(Nx, d=dx))
fy = np.fft.fftshift(np.fft.fftfreq(Ny, d=dy))

dfx = fx[1] - fx[0]
dfy = fy[1] - fy[0]

X, Y = np.meshgrid(x, y, indexing="xy")
FX, FY = np.meshgrid(fx, fy, indexing="xy")

# Parâmetros do par rect(ax) rect(by)
a = 1.0
b = 0.8


# ============================================================
# Caso 1: rect(ax) rect(by) -> 1/|ab| sinc(fx/a) sinc(fy/b)
# ============================================================

# Função de entrada no domínio espacial
f_rect_2d = rect(a * X) * rect(b * Y)

# Transformada analítica
F_sinc_2d_analitica = (1 / np.abs(a * b)) * \
                      sinc_normalizada(FX / a) * \
                      sinc_normalizada(FY / b)

# DFT 2D por Simpson
F_sinc_2d_simpson = dft2_simpson(x, y, f_rect_2d, fx, fy)

# DFT 2D usando FFT do Python
F_sinc_2d_fft = dx * dy * np.fft.fftshift(
    np.fft.fft2(
        np.fft.ifftshift(f_rect_2d)
    )
)


# ============================================================
# Caso 2: sinc 2D -> rect 2D
# ============================================================

# Função no domínio da frequência
F_sinc_2d = F_sinc_2d_analitica

# Transformada inversa analítica
f_rect_2d_analitica = f_rect_2d

# IDFT 2D por Simpson
f_rect_2d_simpson = idft2_simpson(fx, fy, F_sinc_2d, x, y)

# IDFT 2D usando IFFT do Python
f_rect_2d_ifft = (Nx * Ny * dfx * dfy) * np.fft.fftshift(
    np.fft.ifft2(
        np.fft.ifftshift(F_sinc_2d)
    )
)


# ============================================================
# Erros numéricos
# ============================================================

erro_sinc_simpson = np.max(np.abs(np.real(F_sinc_2d_simpson) - F_sinc_2d_analitica))
erro_sinc_fft = np.max(np.abs(np.real(F_sinc_2d_fft) - F_sinc_2d_analitica))

erro_rect_simpson = np.max(np.abs(np.real(f_rect_2d_simpson) - f_rect_2d_analitica))
erro_rect_ifft = np.max(np.abs(np.real(f_rect_2d_ifft) - f_rect_2d_analitica))

print("Erros máximos:")
print(f"DFT 2D Simpson  -> sinc 2D: {erro_sinc_simpson:.4e}")
print(f"DFT 2D Python   -> sinc 2D: {erro_sinc_fft:.4e}")
print(f"IDFT 2D Simpson -> rect 2D: {erro_rect_simpson:.4e}")
print(f"IDFT 2D Python  -> rect 2D: {erro_rect_ifft:.4e}")


# ============================================================
# Magnitude e fase
# ============================================================

mag_sinc_simpson, fase_sinc_simpson = magnitude_e_fase_2d(F_sinc_2d_simpson)
mag_sinc_fft, fase_sinc_fft = magnitude_e_fase_2d(F_sinc_2d_fft)
mag_sinc_analitica, fase_sinc_analitica = magnitude_e_fase_2d(F_sinc_2d_analitica)

mag_rect_simpson, fase_rect_simpson = magnitude_e_fase_2d(f_rect_2d_simpson)
mag_rect_ifft, fase_rect_ifft = magnitude_e_fase_2d(f_rect_2d_ifft)
mag_rect_analitica, fase_rect_analitica = magnitude_e_fase_2d(f_rect_2d_analitica)


# ============================================================
# Janelas para visualização
# ============================================================

janela_fx = np.abs(fx) <= 5
janela_fy = np.abs(fy) <= 5

janela_x = np.abs(x) <= 3
janela_y = np.abs(y) <= 3

extent_f = [
    fx[janela_fx][0],
    fx[janela_fx][-1],
    fy[janela_fy][0],
    fy[janela_fy][-1]
]

extent_xy = [
    x[janela_x][0],
    x[janela_x][-1],
    y[janela_y][0],
    y[janela_y][-1]
]


def recorte_2d(M, mascara_y, mascara_x):
    return M[np.ix_(mascara_y, mascara_x)]


# ============================================================
# Figura 1: comparação principal em uma única janela
# ============================================================

fig, axs = plt.subplots(2, 3, figsize=(16, 9))

fig.suptitle("rect(ax) rect(by) <-> 1/|ab| sinc(fx/a) sinc(fy/b)",
             fontsize=15)

# ----------------------------
# Linha 1: Transformada 2D
# ----------------------------

dados_transformada = [
    np.real(F_sinc_2d_simpson),
    np.real(F_sinc_2d_fft),
    F_sinc_2d_analitica
]

titulos_transformada = [
    "DFT 2D por Simpson",
    "DFT 2D Python - FFT2",
    "Resultado analítico"
]

for i in range(3):
    im = axs[0, i].imshow(
        recorte_2d(dados_transformada[i], janela_fy, janela_fx),
        extent=extent_f,
        origin="lower",
        aspect="auto"
    )

    axs[0, i].set_title(titulos_transformada[i])
    axs[0, i].set_xlabel("fx")
    axs[0, i].set_ylabel("fy")
    fig.colorbar(im, ax=axs[0, i], shrink=0.8)

# ----------------------------
# Linha 2: Transformada inversa 2D
# ----------------------------

dados_inversa = [
    np.real(f_rect_2d_simpson),
    np.real(f_rect_2d_ifft),
    f_rect_2d_analitica
]

titulos_inversa = [
    "IDFT 2D por Simpson",
    "IDFT 2D Python - IFFT2",
    "Resultado analítico"
]

for i in range(3):
    im = axs[1, i].imshow(
        recorte_2d(dados_inversa[i], janela_y, janela_x),
        extent=extent_xy,
        origin="lower",
        aspect="auto",
        vmin=-0.2,
        vmax=1.2
    )

    axs[1, i].set_title(titulos_inversa[i])
    axs[1, i].set_xlabel("x")
    axs[1, i].set_ylabel("y")
    fig.colorbar(im, ax=axs[1, i], shrink=0.8)

plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig("comparacao_2d_rect_sinc.png", dpi=300)
plt.show()


# ============================================================
# Figura 2: magnitude da transformada e da inversa
# ============================================================

fig, axs = plt.subplots(2, 3, figsize=(16, 9))

fig.suptitle("Magnitude", fontsize=15)

dados_mag_transformada = [
    mag_sinc_simpson,
    mag_sinc_fft,
    mag_sinc_analitica
]

dados_mag_inversa = [
    mag_rect_simpson,
    mag_rect_ifft,
    mag_rect_analitica
]

for i in range(3):
    im = axs[0, i].imshow(
        recorte_2d(dados_mag_transformada[i], janela_fy, janela_fx),
        extent=extent_f,
        origin="lower",
        aspect="auto"
    )

    axs[0, i].set_title(titulos_transformada[i])
    axs[0, i].set_xlabel("fx")
    axs[0, i].set_ylabel("fy")
    fig.colorbar(im, ax=axs[0, i], shrink=0.8)

for i in range(3):
    im = axs[1, i].imshow(
        recorte_2d(dados_mag_inversa[i], janela_y, janela_x),
        extent=extent_xy,
        origin="lower",
        aspect="auto",
        vmin=0,
        vmax=1.2
    )

    axs[1, i].set_title(titulos_inversa[i])
    axs[1, i].set_xlabel("x")
    axs[1, i].set_ylabel("y")
    fig.colorbar(im, ax=axs[1, i], shrink=0.8)

plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig("magnitude_2d_rect_sinc.png", dpi=300)
plt.show()


# ============================================================
# Figura 3: fase da transformada e da inversa
# ============================================================

fig, axs = plt.subplots(2, 3, figsize=(16, 9))

fig.suptitle("Fase", fontsize=15)

dados_fase_transformada = [
    fase_sinc_simpson,
    fase_sinc_fft,
    fase_sinc_analitica
]

dados_fase_inversa = [
    fase_rect_simpson,
    fase_rect_ifft,
    fase_rect_analitica
]

for i in range(3):
    im = axs[0, i].imshow(
        recorte_2d(dados_fase_transformada[i], janela_fy, janela_fx),
        extent=extent_f,
        origin="lower",
        aspect="auto",
        vmin=-np.pi,
        vmax=np.pi
    )

    axs[0, i].set_title(titulos_transformada[i])
    axs[0, i].set_xlabel("fx")
    axs[0, i].set_ylabel("fy")
    fig.colorbar(im, ax=axs[0, i], shrink=0.8)

for i in range(3):
    im = axs[1, i].imshow(
        recorte_2d(dados_fase_inversa[i], janela_y, janela_x),
        extent=extent_xy,
        origin="lower",
        aspect="auto",
        vmin=-np.pi,
        vmax=np.pi
    )

    axs[1, i].set_title(titulos_inversa[i])
    axs[1, i].set_xlabel("x")
    axs[1, i].set_ylabel("y")
    fig.colorbar(im, ax=axs[1, i], shrink=0.8)

plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig("fase_2d_rect_sinc.png", dpi=300)
plt.show()


# ============================================================
# Figura 4: cortes centrais para facilitar comparação
# ============================================================

idx_fy0 = np.argmin(np.abs(fy))
idx_y0 = np.argmin(np.abs(y))

fig, axs = plt.subplots(1, 2, figsize=(14, 5))

fig.suptitle("Cortes centrais 1D extraídos do caso 2D", fontsize=14)

# Corte em fy = 0 da sinc 2D
axs[0].plot(fx[janela_fx],
            np.real(F_sinc_2d_simpson[idx_fy0, janela_fx]),
            label="DFT 2D Simpson")

axs[0].plot(fx[janela_fx],
            np.real(F_sinc_2d_fft[idx_fy0, janela_fx]),
            "--",
            label="FFT2 Python")

axs[0].plot(fx[janela_fx],
            F_sinc_2d_analitica[idx_fy0, janela_fx],
            ":",
            linewidth=3,
            label="Analítica")

axs[0].set_title("Corte central da transformada: fy = 0")
axs[0].set_xlabel("fx")
axs[0].set_ylabel("Amplitude")
axs[0].grid(True, alpha=0.3)
axs[0].legend()

# Corte em y = 0 da rect 2D
axs[1].plot(x[janela_x],
            np.real(f_rect_2d_simpson[idx_y0, janela_x]),
            label="IDFT 2D Simpson")

axs[1].plot(x[janela_x],
            np.real(f_rect_2d_ifft[idx_y0, janela_x]),
            "--",
            label="IFFT2 Python")

axs[1].plot(x[janela_x],
            f_rect_2d_analitica[idx_y0, janela_x],
            ":",
            linewidth=3,
            label="Analítica")

axs[1].set_title("Corte central da inversa: y = 0")
axs[1].set_xlabel("x")
axs[1].set_ylabel("Amplitude")
axs[1].set_ylim(-0.25, 1.25)
axs[1].grid(True, alpha=0.3)
axs[1].legend()

plt.tight_layout(rect=[0, 0, 1, 0.92])
plt.savefig("cortes_centrais_2d_rect_sinc.png", dpi=300)
plt.show()


# ============================================================
# Estudo de convergência em função de N
# ============================================================
#
# Objetivo:
# Verificar como o erro numérico muda quando aumentamos N.
#
# Comparação feita:
# 1) DFT 2D por Simpson 1/3 composto
# 2) DFT 2D por FFT2 do Python
#
# Também é feita a análise da inversa:
# 3) IDFT 2D por Simpson 1/3 composto
# 4) IDFT 2D por IFFT2 do Python
#
# Métrica usada:
# RMSE = raiz do erro quadrático médio
# ============================================================


def rmse(A, B):
    """
    Calcula o erro quadrático médio entre A e B.
    Usa módulo para funcionar com sinais reais ou complexos.
    """
    return np.sqrt(np.mean(np.abs(A - B)**2))


def estudo_convergencia_2d(N_values, Lx, Ly, a, b, fmax_erro=5):
    """
    Executa o estudo de convergência para vários valores de N.

    N_values:
        Lista de valores ímpares de N.

    Lx, Ly:
        Tamanho total da janela espacial em x e y.

    a, b:
        Parâmetros da função rect(a x) rect(b y).

    fmax_erro:
        Limite de frequência usado para calcular o erro da DFT.
        Isso evita que o erro seja dominado pelas regiões muito distantes
        do espectro.
    """

    erros_dft_simpson = []
    erros_dft_fft = []

    erros_idft_simpson = []
    erros_idft_ifft = []

    for N in N_values:

        if N % 2 == 0:
            raise ValueError("Todos os valores de N devem ser ímpares para Simpson 1/3.")

        print(f"Calculando para N = {N}...")

        # ------------------------------------------------------------
        # Malha espacial
        # ------------------------------------------------------------

        Nx = N
        Ny = N

        dx = Lx / Nx
        dy = Ly / Ny

        x = (np.arange(Nx) - Nx // 2) * dx
        y = (np.arange(Ny) - Ny // 2) * dy

        X, Y = np.meshgrid(x, y, indexing="xy")

        # ------------------------------------------------------------
        # Malha de frequências associada à FFT
        # ------------------------------------------------------------

        fx = np.fft.fftshift(np.fft.fftfreq(Nx, d=dx))
        fy = np.fft.fftshift(np.fft.fftfreq(Ny, d=dy))

        dfx = fx[1] - fx[0]
        dfy = fy[1] - fy[0]

        FX, FY = np.meshgrid(fx, fy, indexing="xy")

        # ------------------------------------------------------------
        # Função de entrada: rect(a x) rect(b y)
        # ------------------------------------------------------------

        f_rect_2d = rect(a * X) * rect(b * Y)

        # ------------------------------------------------------------
        # Resultado analítico da transformada
        #
        # rect(a x) rect(b y)
        #       <->
        # 1/|ab| sinc(fx/a) sinc(fy/b)
        # ------------------------------------------------------------

        F_sinc_2d_analitica = (1 / np.abs(a * b)) * \
                              sinc_normalizada(FX / a) * \
                              sinc_normalizada(FY / b)

        # ------------------------------------------------------------
        # DFT 2D por Simpson
        # ------------------------------------------------------------

        F_sinc_2d_simpson = dft2_simpson(
            x, y,
            f_rect_2d,
            fx, fy
        )

        # ------------------------------------------------------------
        # DFT 2D por FFT2
        # ------------------------------------------------------------

        F_sinc_2d_fft = dx * dy * np.fft.fftshift(
            np.fft.fft2(
                np.fft.ifftshift(f_rect_2d)
            )
        )

        # ------------------------------------------------------------
        # Erro da DFT em uma janela central de frequência
        # ------------------------------------------------------------

        mascara_f = (np.abs(FX) <= fmax_erro) & (np.abs(FY) <= fmax_erro)

        erro_dft_simpson = rmse(
            F_sinc_2d_simpson[mascara_f],
            F_sinc_2d_analitica[mascara_f]
        )

        erro_dft_fft = rmse(
            F_sinc_2d_fft[mascara_f],
            F_sinc_2d_analitica[mascara_f]
        )

        erros_dft_simpson.append(erro_dft_simpson)
        erros_dft_fft.append(erro_dft_fft)

        # ------------------------------------------------------------
        # Transformada inversa
        # ------------------------------------------------------------

        f_rect_2d_analitica = f_rect_2d

        # IDFT 2D por Simpson
        f_rect_2d_simpson = idft2_simpson(
            fx, fy,
            F_sinc_2d_analitica,
            x, y
        )

        # IDFT 2D por IFFT2
        f_rect_2d_ifft = (Nx * Ny * dfx * dfy) * np.fft.fftshift(
            np.fft.ifft2(
                np.fft.ifftshift(F_sinc_2d_analitica)
            )
        )

        # ------------------------------------------------------------
        # Erro da IDFT
        # ------------------------------------------------------------

        erro_idft_simpson = rmse(
            np.real(f_rect_2d_simpson),
            f_rect_2d_analitica
        )

        erro_idft_ifft = rmse(
            np.real(f_rect_2d_ifft),
            f_rect_2d_analitica
        )

        erros_idft_simpson.append(erro_idft_simpson)
        erros_idft_ifft.append(erro_idft_ifft)

    return {
        "N": np.array(N_values),
        "erro_dft_simpson": np.array(erros_dft_simpson),
        "erro_dft_fft": np.array(erros_dft_fft),
        "erro_idft_simpson": np.array(erros_idft_simpson),
        "erro_idft_ifft": np.array(erros_idft_ifft)
    }


# ============================================================
# Valores de N para o estudo
# ============================================================

# Todos precisam ser ímpares por causa do Simpson 1/3 composto.
# Se quiser mais rápido, use menos pontos.
# Se quiser mais precisão, pode aumentar até 301 ou 401.

N_values = [51, 75, 101, 151, 201, 251]

# Mantém o tamanho físico da janela espacial fixo
Lx = 8.0
Ly = 8.0

resultados_conv = estudo_convergencia_2d(
    N_values=N_values,
    Lx=Lx,
    Ly=Ly,
    a=a,
    b=b,
    fmax_erro=5
)


# ============================================================
# Impressão dos resultados
# ============================================================

print("\nTabela de convergência:")
print("N\tDFT Simpson\tDFT FFT2\tIDFT Simpson\tIDFT IFFT2")

for i, N in enumerate(resultados_conv["N"]):
    print(
        f"{N}\t"
        f"{resultados_conv['erro_dft_simpson'][i]:.4e}\t"
        f"{resultados_conv['erro_dft_fft'][i]:.4e}\t"
        f"{resultados_conv['erro_idft_simpson'][i]:.4e}\t"
        f"{resultados_conv['erro_idft_ifft'][i]:.4e}"
    )


# ============================================================
# Plot de convergência
# ============================================================

fig, axs = plt.subplots(1, 2, figsize=(14, 5))

fig.suptitle("Estudo de Convergência em função de N", fontsize=15)

# ------------------------------------------------------------
# Convergência da DFT 2D
# ------------------------------------------------------------

axs[0].semilogy(
    resultados_conv["N"],
    resultados_conv["erro_dft_simpson"],
    "o-",
    label="DFT 2D - Simpson 1/3"
)

axs[0].semilogy(
    resultados_conv["N"],
    resultados_conv["erro_dft_fft"],
    "s--",
    label="DFT 2D - FFT2 Python"
)

axs[0].set_title("Convergência da Transformada 2D")
axs[0].set_xlabel("N")
axs[0].set_ylabel("Erro RMSE")
axs[0].grid(True, which="both", alpha=0.3)
axs[0].legend()


# ------------------------------------------------------------
# Convergência da IDFT 2D
# ------------------------------------------------------------

axs[1].semilogy(
    resultados_conv["N"],
    resultados_conv["erro_idft_simpson"],
    "o-",
    label="IDFT 2D - Simpson 1/3"
)

axs[1].semilogy(
    resultados_conv["N"],
    resultados_conv["erro_idft_ifft"],
    "s--",
    label="IDFT 2D - IFFT2 Python"
)

axs[1].set_title("Convergência da Transformada Inversa 2D")
axs[1].set_xlabel("N")
axs[1].set_ylabel("Erro RMSE")
axs[1].grid(True, which="both", alpha=0.3)
axs[1].legend()

plt.tight_layout(rect=[0, 0, 1, 0.92])
plt.savefig("convergencia_N_dft2d_idft2d.png", dpi=300)
plt.show()