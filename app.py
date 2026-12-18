import numpy as np
import streamlit as st
import model

# Настройка страницы
st.set_page_config(page_title="Моделирование игры", layout="centered")

# Инициализация состояния (какой экран сейчас открыт)
if "screen" not in st.session_state:
    st.session_state.screen = "input"
if "results" not in st.session_state:
    st.session_state.results = None


# ЭКРАН 1: Параметры игры
if st.session_state.screen == "input":
    st.title("Исходные данные")

    st.write("Система, описывающее движение:")
    st.latex(r"""
        \begin{cases}
        \dot{x}(t) = Ax(t) + Bu(t) + Cv(t), \\
        x(t_0) = x_0
        \end{cases}
    """)
    st.write(r"где $x \in R^4, u \in R^2, v \in R^1$.")

    st.latex(r"""
        A = \begin{pmatrix}
        0 & 0 & 1 & 0 \\
        0 & 0 & 0 & 1 \\
        \lambda_1^2 & 0 & 0 & 0 \\
        0 & \lambda_2^2 & 0 & 0
        \end{pmatrix}, \quad
        B = \begin{pmatrix}
        0 & 0 \\
        0 & 0 \\
        1 & 0 \\
        0 & 1
        \end{pmatrix}, \quad
        C = \begin{pmatrix}
        0 \\
        0 \\
        c_1 \\
        c_2
        \end{pmatrix},
    """)
    st.latex(r"""
        \lambda_1=0.6, \lambda_2=0.4, c_1=1, c_2=1.
    """)

    st.latex(r"""
        \Phi(t) = \begin{pmatrix}
        \varphi(t) & 0 \\
        0 & \varphi(t) \\
        \end{pmatrix}, \quad
        \Psi(t) = \psi(t),
    """)
    st.latex(r"""
        \varphi(t) = const:= 0.5, \psi(t) = const \in \{1, 1.1, 1.5\}.
    """)

    st.write("Показатель качества:")
    st.latex(r"""
        \gamma(x(\cdot), u(\cdot), v(\cdot)) = \sum_{i=1}^{m=2} x_i^2(\vartheta) + \int_T \left[ \langle \Phi(s) u(s), u(s) \rangle - \langle \Psi(s) v(s), v(s) \rangle \right] ds,
    """)
    st.latex(r"""
        T = [t_0, \vartheta] = [0, 5]
    """)

    # Поля для ввода и выбора
    st.write("Начальный вектор $x_0$:")
    default_x0 = [-0.5, -0.5, 1.0, 0.0]
    cols = st.columns(4)
    x0 = []
    for i, col in enumerate(cols):
        with col:
            val = st.number_input(
                label=f"$x_{{0,{i+1}}}$",
                value=default_x0[i],
                step=0.05,
                key=f"x0_{i}",
            )
            x0.append(val)
    x_0_np = np.array(x0)

    st.write("Выбор стратегий:")
    col1, col2 = st.columns(2)
    with col1:
        strategy_1 = st.segmented_control(
            "Стратегия $U$ (управление)",
            options=["Оптимальная", "Неоптимальная"],
            default="Оптимальная",
            key="strat_1",
        )
    with col2:
        strategy_2 = st.segmented_control(
            "Стратегия $V$ (помеха)",
            options=["Оптимальная", "Неоптимальная"],
            default="Оптимальная",
            key="strat_2",
        )

    # Кнопка запуска
    if st.button("Запустить моделирование", type="primary", use_container_width=True):
        with st.spinner("Выполняется расчет..."):
            res = model.run(x_0_np, strategy_1 == "Оптимальная", strategy_2 == "Оптимальная")

            st.session_state.input = (x_0_np, strategy_1, strategy_2)
            st.session_state.results = res

            st.session_state.screen = "output"
            st.rerun()

# ЭКРАН 2: Результаты и графики
elif st.session_state.screen == "output":
    # Принудительная прокрутка страницы в самый верх
    st.html("<style>iframe { display: none; }</style>")
    st.iframe(
        """
            <script>
                const mainContainer = window.parent.document.querySelector('[data-testid="stMain"]');
                if (mainContainer) {
                    mainContainer.scrollTo({ top: 0, behavior: 'instant' });
                }
            </script>
            """,
        height=1,
    )

    st.title("Результаты моделирования")

    x0, s1, s2 = st.session_state.input
    if x0 is None or s1 is None or s2 is None:
        raise ValueError("Failed to load input")

    with st.container(border=True):
        st.write("*Введенные параметры*")
        col1, col2, col3 = st.columns([2, 1, 1])

        with col1:
            st.write(fr"$x_0 = ({x0[0]}, {x0[1]}, {x0[2]}, {x0[3]})$")

        with col2:
            st.markdown(f"Стратегия $U$: `{s1}`")

        with col3:
            st.markdown(f"Стратегия $V$: `{s2}`")

    res = st.session_state.results
    if res is None:
        raise ValueError("Failed to load results")
    
    tabs = st.tabs([fr"$\psi = {psi}$" for psi in res])
    for tab, psi in zip(tabs, res):
        data = res[psi]
        with tab:
            gamma = data["gamma"]
            rho = data["rho"]

            st.subheader(rf"Параметр $\psi = {psi}$")

            if np.isclose(gamma, rho, rtol=1e-3):
                comp_text = r"$\gamma \approx \rho$"
            elif gamma < rho:
                comp_text = r"$\gamma < \rho$"
            else:
                comp_text = r"$\gamma > \rho$"

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric(
                    label=r"Показатель качества $\gamma$",
                    value=f"{gamma:.5f}",
                )
            with col2:
                st.metric(
                    label=r"Цена игры $\rho(t_0, x_0)$",
                    value=f"{rho:.5f}",
                )
            with col3:
                st.metric(
                    label=r"Сравнение (с точностью $0.1\%$)",
                    value=comp_text,
                )

            st.divider()

            _, col_top, _ = st.columns([1, 2, 1])
            with col_top:
                st.pyplot(data["figs"][0])

            col_bottom_left, col_bottom_right = st.columns(2)
            with col_bottom_left:
                st.pyplot(data["figs"][1])
            with col_bottom_right:
                st.pyplot(data["figs"][2])

    if st.button("← Изменить параметры"):
        st.session_state.screen = "input"
        st.rerun()