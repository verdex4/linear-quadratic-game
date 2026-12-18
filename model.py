import numpy as np
from scipy.integrate import quad, quad_vec, solve_ivp
import matplotlib.pyplot as plt

# железные константы

m = 2

t0, theta, N = 0, 5, 1000 # шаг 0.005
T = np.linspace(t0, theta, N)

L1 = 0.6
L2 = 0.4
A = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [L1**2, 0, 0, 0], [0, L2**2, 0, 0]])

B = np.array([[0, 0], [0, 0], [1, 0], [0, 1]])

c1 = 1
c2 = 1
C = np.array([[0], [0], [c1], [c2]])

phi = 0.5
Phi = np.array([[phi, 0], [0, phi]])

psi_values = (1, 1.1, 1.5)
# Psi = np.array([[psi]])

def run(x0_input, is_opt_u, is_opt_v) -> dict[float, dict]:
    global x0, U, V, Psi, sol
    
    x0 = x0_input
    if is_opt_u:
        U = U_opt
    else:
        U = U_subopt
    if is_opt_v:
        V = V_opt
    else:
        V = V_subopt

    res = {psi: {} for psi in psi_values} # значения при разных psi
    for psi in psi_values:
        Psi = np.array([[psi]])
        sol = solve_differential_equation()
        res[psi]["gamma"] = gamma()
        res[psi]["rho"] = rho(t0, x0)
        x = sol.sol(T)
        res[psi]["x"] = x
        res[psi]["figs"] = [
            make_plot(x[0], x[1], r'$x_1$', r'$x_2$', r"Траектория движения $(x_1, x_2)$"),
            make_plot(x[0], x[2], r'$x_1$', r'$x_3$', r"Фазовая траектория $(x_1, x_3)$"),
            make_plot(x[1], x[3], r'$x_2$', r'$x_4$', r"Фазовая траектория $(x_2, x_4)$")
        ]
        
    return res


def Y(theta, t):
    """Матрица 2x4"""
    return np.array([
        [np.cosh(L1 * (theta - t)), 0, 1/L1 * np.sinh(L1 * (theta - t)), 0],
        [0, np.cosh(L2 * (theta - t)), 0, 1/L2 * np.sinh(L2 * (theta - t))]
    ])

def Q(t):
    """Матрица 2x2"""
    y = Y(theta, t)
    return 1/4 * y @ (C @ np.linalg.inv(Psi) @ C.T - B @ np.linalg.inv(Phi) @ B.T) @ y.T

def R(t):
    """Матрица 2x2"""
    return np.linalg.inv(np.eye(m) - 4 * quad_vec(Q, t, theta)[0])

def rho(t, x):
    """Цена игры в момент t и состояния x (R^4)"""
    y = Y(theta, t) @ x
    return (y.T @ R(t) @ y).item()


def U_opt(t, x=None):
    """Оптимальная стратегия управления в момент времени t и состояния x (R^4)

    Матрица 2x1
    """
    if x is None:
        x = sol.sol(t)
    return -np.linalg.inv(Phi) @ B.T @ Y(theta, t).T @ R(t) @ Y(theta, t) @ x

def V_opt(t, x=None):
    """Оптимальная стратегия помехи в момент времени t и состояния x (R^4)

    Матрица 1x1
    """
    if x is None:
        x = sol.sol(t)
    return np.linalg.inv(Psi) @ C.T @ Y(theta, t).T @ R(t) @ Y(theta, t) @ x

def U_subopt(t, x=None):
    """Неоптимальная стратегия управления в момент времени t и состояния x (R^4)

    Матрица 2x1
    """
    return U_opt(t, x) * np.array([1.03, 0.99])

def V_subopt(t, x=None):
    """Неоптимальная стратегия помехи в момент времени t и состояния x (R^4)

    Матрица 1x1
    """
    return np.array([np.sin(t)])

def solve_differential_equation():
    return solve_ivp(
        lambda t, x: A @ x + B @ U(t, x) + C @ V(t, x),
        (t0, theta),
        x0.flatten(),
        dense_output=True
    )

def gamma():
    r"""Показатель качества

    Согласно задаче, он состоит из трех слагаемых:
    - штраф: \sum_{i=1}^{m=2}x_i^2(\vartheta)
    - энергия экипажа: \int_{t_0}^{\vartheta}{[U^T(t,x)\Phi(t)U(t,x)]dt}
    - энергия ветрового генератора: \int_{t_0}^{\vartheta}{[V^T(t,x)\Psi(t)V(t,x)]dt}
    """

    def calc_energy(t, S, M):
        """Подынтегральная функция энергии, где
            - t - момент времени
            - S - функция-стратегия (U или V)
            - M - матрица усилий (Фи или Пси)
        """
        s = S(t) # Запускаем стратегию без x (он найдется сам через решенный диффур с помощью времени)
        return (s.T @ M @ s).item()

    x_theta = sol.sol(theta) # R^4
    penalty = x_theta[0] * x_theta[0] + x_theta[1] * x_theta[1] # x1^2 + x2^2
    # t подставится сам, а следующие аргументы передаем вручную
    # quad возвращает (значение, точность)
    crew_energy = quad(calc_energy, t0, theta, args=(U, Phi))[0] 
    generator_energy = quad(calc_energy, t0, theta, args=(V, Psi))[0]
    return penalty + crew_energy - generator_energy

def make_plot(x1, x2, x1_label, x2_label, title):
    fig, ax = plt.subplots(figsize=(6.5, 5.2))

    ax.plot(x1, x2, zorder=2)

    # Начальная точка и подпись рядом
    ax.scatter(x1[0], x2[0], color='green', s=40, zorder=3)
    ax.annotate(r'$t_0$', xy=(x1[0], x2[0]), xytext=(6, 4), 
                textcoords='offset points', color='green', fontsize=11, fontweight='bold')

    # Конечная точка и подпись рядом
    ax.scatter(x1[-1], x2[-1], color='red', s=50, marker='X', zorder=3)
    ax.annotate(r'$\vartheta$', xy=(x1[-1], x2[-1]), xytext=(6, 4), 
                textcoords='offset points', color='red', fontsize=11, fontweight='bold')

    # Включаем сетку на заднем плане
    ax.grid(True, linestyle='--', alpha=0.6, zorder=1)

    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)

    has_x_zero = (xlim[0] <= 0 <= xlim[1])
    has_y_zero = (ylim[0] <= 0 <= ylim[1]) 

    if has_x_zero:
        ax.spines['right'].set_color('none')
        ax.spines['left'].set_position('zero')
        ax.spines['left'].set_linewidth(1.2)
        
        if ylim[1] > 0:
            ax.plot(0, ylim[1], "^k", markersize=6, clip_on=False)
            ax.annotate(x2_label, xy=(0, ylim[1]), xytext=(8, -4), 
                        textcoords='offset points', fontsize=12)
        else:
            # Стрелки нет (y < 0): ставим подпись посередине жирной вертикальной оси
            ymid = (ylim[0] + ylim[1]) / 2
            ax.annotate(x2_label, xy=(0, ymid), xytext=(8, 0), 
                        textcoords='offset points', fontsize=12, ha='left', va='center')
        
        yticks = [t for t in ax.get_yticks() if not np.isclose(t, 0) and ylim[0] <= t <= ylim[1]]
        ax.set_yticks(yticks)
    else:
        if xlim[1] < 0:
            # Весь график в x < 0 -> ось x2 ставим справа (ближе к нулю)
            ax.spines['left'].set_color('none')
            ax.yaxis.tick_right()
            ax.yaxis.set_label_position('right')
            if has_y_zero:
                ax.spines['right'].set_color('#888888')
        else:
            # Весь график в x > 0 -> ось x2 остаётся слева
            ax.spines['right'].set_color('none')
            if has_y_zero:
                ax.spines['left'].set_color('#888888')
                
        ax.set_ylabel(x2_label, fontsize=12)

    if has_y_zero:
        ax.spines['top'].set_color('none')
        ax.spines['bottom'].set_position('zero')
        ax.spines['bottom'].set_linewidth(1.2)
        
        if xlim[1] > 0:
            ax.plot(xlim[1], 0, ">k", markersize=6, clip_on=False)
            ax.annotate(x1_label, xy=(xlim[1], 0), xytext=(-2, -16), 
                        textcoords='offset points', fontsize=12)
        else:
            # Стрелки нет (x < 0): ставим подпись посередине жирной горизонтальной оси
            xmid = (xlim[0] + xlim[1]) / 2
            ax.annotate(x1_label, xy=(xmid, 0), xytext=(0, 8), 
                        textcoords='offset points', fontsize=12, ha='center', va='bottom')
        
        if not has_x_zero:
            xticks = [t for t in ax.get_xticks() if not np.isclose(t, 0) and xlim[0] <= t <= xlim[1]]
            ax.set_xticks(xticks)
    else:
        if ylim[1] < 0:
            # Весь график в y < 0 -> ось x1 ставим сверху (ближе к нулю)
            ax.spines['bottom'].set_color('none')
            ax.xaxis.tick_top()
            ax.xaxis.set_label_position('top')
            if has_x_zero:
                ax.spines['top'].set_color('#888888')
        else:
            # Весь график в y > 0 -> ось x1 остаётся снизу
            ax.spines['top'].set_color('none')
            if has_x_zero:
                ax.spines['bottom'].set_color('#888888')
                
        ax.set_xlabel(x1_label, fontsize=12)

    ax.set_title(title, fontsize=14, pad=20)

    return fig