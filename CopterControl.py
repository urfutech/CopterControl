"""
CopterControl.py — Симулятор динамики квадрокоптера.

Физическая модель основана на уравнениях Эйлера для вращательного движения
и матрице поворота ZYX (углы Тейта–Брайана: рыскание→тангаж→крен) для
перевода тяги из системы тела в инерциальную систему координат.

Управление в реальном времени осуществляется через клавиатуру,
графики отрисовываются с помощью Matplotlib (FuncAnimation).
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


class Copter:
    """
    Физическая модель квадрокоптера.

    Состояние описывается 12 переменными:
        - положение:       x, y, z          (инерциальная СК, метры)
        - линейные скорости: x_v, y_v, z_v  (инерциальная СК, м/с)
        - углы Тейта–Брайана: phi (крен), theta (тангаж), psi (рыскание), рад
        - угловые скорости: phi_v, theta_v, psi_v (СК тела, рад/с)

    Управление — четыре скалярных воздействия:
        U1 — суммарная тяга (Н)
        U2 — момент вокруг оси X (крен, Н·м)
        U3 — момент вокруг оси Y (тангаж, Н·м)
        U4 — момент вокруг оси Z (рыскание, Н·м)
    """

    def __init__(self):
        # ── Массо-габаритные характеристики ──────────────────────────────────
        self.m = 0.429      # масса, кг
        self.l = 0.178      # длина плеча (от центра до мотора), м
        self.g = 9.81       # ускорение свободного падения, м/с²

        # ── Аэродинамическое демпфирование ───────────────────────────────────
        # Упрощённая модель: сила/момент сопротивления пропорциональны скорости.
        # Заменяет полную аэродинамическую модель при малых скоростях.
        self.demph_linear  = 0.1    # коэффициент линейного демпфирования, кг/с
        # Уменьшено с 0.05 до 0.008: прежнее значение гасило угловые скорости
        # быстрее, чем они успевали накопиться при малых моментах U2/U3/U4.
        self.demph_angular = 0.008  # коэффициент углового демпфирования, кг·м²/с

        # ── Моменты инерции (диагональный тензор) ────────────────────────────
        # Для квадрокоптера Ixx ≈ Iyy (симметрия), Izz > Ixx (плоская форма).
        self.x_inertion = 0.0022   # Ixx, кг·м²
        self.y_inertion = 0.0029   # Iyy, кг·м²
        self.z_inertion = 0.0048   # Izz, кг·м²

        # ── Шаг численного интегрирования ────────────────────────────────────
        # Метод Эйлера первого порядка; при dt=0.01 с достаточно стабилен
        # для данных параметров. При более высокой скорости рассмотреть RK4.
        self.dt = 0.01  # с

        # ── Начальное положение (инерциальная СК) ────────────────────────────
        self.x = 0.0  # м
        self.y = 0.0  # м
        self.z = 0.0  # м

        # ── Начальные линейные скорости ───────────────────────────────────────
        self.x_velocity = 0.0  # м/с
        self.y_velocity = 0.0  # м/с
        self.z_velocity = 0.0  # м/с

        # ── Начальные углы ориентации (ZYX: рыскание → тангаж → крен) ────────
        self.phi   = 0.0   # крен  (Roll),  рад
        self.theta = 0.0   # тангаж (Pitch), рад
        self.psi   = 0.0   # рыскание (Yaw), рад

        # Ограничение углов крена и тангажа — предотвращает перевороты
        # и выход модели за область линейного режима.
        self.max_angle = np.pi / 4  # 45°, рад

        # ── Начальные угловые скорости ────────────────────────────────────────
        self.phi_velocity   = 0.0  # рад/с
        self.theta_velocity = 0.0  # рад/с
        self.psi_velocity   = 0.0  # рад/с

        # ── Начальные управляющие воздействия ────────────────────────────────
        # U1 инициализируется тягой висения (компенсирует силу тяжести),
        # чтобы коптер не падал при старте симуляции.
        self.U1 = self.m * self.g  # тяга висения, Н
        self.U2 = 0.0              # момент крена, Н·м
        self.U3 = 0.0              # момент тангажа, Н·м
        self.U4 = 0.0              # момент рыскания, Н·м

        # ── Диапазоны управляющих воздействий (подобраны экспериментально) ───
        self.U1_delta = 1.0 * self.m * self.g  # макс. прибавка/убавка тяги, Н
        # Увеличены с 0.005 до 0.05 Н·м: прежние значения давали угловое
        # ускорение ~2 рад/с², которое мгновенно гасилось демпфированием.
        self.U2_max   = 0.05   # макс. момент крена, Н·м
        self.U3_max   = 0.05   # макс. момент тангажа, Н·м
        self.U4_max   = 0.02   # макс. момент рыскания, Н·м

        # ── Кольцевой буфер истории для отрисовки траектории ─────────────────
        # Хранит последние history_length шагов; старые точки вытесняются.
        self.history_length = 500
        self.x_history: list[float] = []
        self.y_history: list[float] = []
        self.z_history: list[float] = []

    def reset(self):
        """Сброс всех состояний к начальным значениям (для рестарта симуляции)."""
        self.x = self.y = self.z = 0.0
        self.x_velocity = self.y_velocity = self.z_velocity = 0.0
        self.phi = self.theta = self.psi = 0.0
        self.phi_velocity = self.theta_velocity = self.psi_velocity = 0.0

        # U1 сбрасывается к тяге висения, а не к нулю — иначе коптер
        # мгновенно упадёт на землю после сброса.
        self.U1 = self.m * self.g
        self.U2 = self.U3 = self.U4 = 0.0

        self.x_history.clear()
        self.y_history.clear()
        self.z_history.clear()

    def set_controls(self, U1: float, U2: float, U3: float, U4: float):
        """
        Установить управляющие воздействия с учётом физических ограничений.

        U1 ограничен снизу нулём (тяга не может быть отрицательной).
        U2–U4 симметрично ограничены максимальными значениями момента.
        """
        self.U1 = max(0, U1)
        self.U2 = np.clip(U2, -self.U2_max, self.U2_max)
        self.U3 = np.clip(U3, -self.U3_max, self.U3_max)
        self.U4 = np.clip(U4, -self.U4_max, self.U4_max)

    def step(self) -> dict:
        """
        Выполнить один шаг интегрирования методом Эйлера (dt = self.dt).

        Порядок вычислений:
            1. Угловые ускорения (уравнения Эйлера с гироскопическими членами)
            2. Интегрирование угловых скоростей + угловое демпфирование
            3. Интегрирование углов; ограничение крена и тангажа
            4. Вычисление тригонометрических функций углов
            5. Линейные ускорения через матрицу поворота ZYX
            6. Интегрирование линейных скоростей + линейное демпфирование
            7. Интегрирование координат; ограничение высоты
            8. Обновление буфера истории

        Возвращает: словарь текущего состояния (см. get_state).
        """

        # ── 1. Угловые ускорения: уравнения Эйлера для твёрдого тела ─────────
        #
        # Уравнение Эйлера для оси X:
        #   Ixx * ω̇x = U2 + (Iyy - Izz) * ωy * ωz
        #
        # Гироскопические члены ((Iyy-Izz)*ωy*ωz и т.д.) учитывают
        # перекрёстное влияние вращений по разным осям. Без них модель
        # некорректно описывает поведение при одновременном вращении.
        phi_euler   = (self.U2 + (self.y_inertion - self.z_inertion) * self.theta_velocity * self.psi_velocity) / self.x_inertion
        theta_euler = (self.U3 + (self.z_inertion - self.x_inertion) * self.phi_velocity   * self.psi_velocity) / self.y_inertion
        psi_euler   = (self.U4 + (self.x_inertion - self.y_inertion) * self.phi_velocity   * self.theta_velocity) / self.z_inertion

        # ── 2. Интегрирование угловых скоростей (Эйлер + демпфирование) ──────
        #
        # ω(t+dt) = ω(t) + (angular_accel - k_angular * ω(t)) * dt
        # Демпфирующий член имитирует аэродинамическое сопротивление вращению.
        self.phi_velocity   += (phi_euler   - self.demph_angular * self.phi_velocity)   * self.dt
        self.theta_velocity += (theta_euler - self.demph_angular * self.theta_velocity) * self.dt
        self.psi_velocity   += (psi_euler   - self.demph_angular * self.psi_velocity)   * self.dt

        # ── 3. Интегрирование углов ───────────────────────────────────────────
        # Упрощение: угловые скорости в СК тела приравниваются производным
        # углов Тейта–Брайана. Это точно только при малых углах, но приемлемо
        # при ограничении |phi|, |theta| <= 45°.
        self.phi   += self.phi_velocity   * self.dt
        self.theta += self.theta_velocity * self.dt
        self.psi   += self.psi_velocity   * self.dt

        # Жёсткое ограничение углов крена и тангажа
        self.phi   = np.clip(self.phi,   -self.max_angle, self.max_angle)
        self.theta = np.clip(self.theta, -self.max_angle, self.max_angle)

        # ── 4. Предварительное вычисление тригонометрии ───────────────────────
        # Кэшируем, чтобы не вычислять одно и то же дважды при подстановке.
        cos_phi   = np.cos(self.phi);   sin_phi   = np.sin(self.phi)
        cos_theta = np.cos(self.theta); sin_theta = np.sin(self.theta)
        cos_psi   = np.cos(self.psi);   sin_psi   = np.sin(self.psi)

        # ── 5. Линейные ускорения (матрица поворота ZYX, тяга → инерц. СК) ───
        #
        # Вектор тяги в СК тела: [0, 0, U1/m]ᵀ
        # После применения матрицы поворота R(psi, theta, phi):
        #
        #   ax = (U1/m) * (cos_phi*sin_theta*cos_psi + sin_phi*sin_psi)
        #   ay = (U1/m) * (cos_phi*sin_theta*sin_psi - sin_phi*cos_psi)
        #   az = (U1/m) * (cos_phi*cos_theta) - g
        #
        # Члены с sin_phi*sin_psi / sin_phi*cos_psi описывают горизонтальную
        # составляющую тяги при кренении (крен порождает боковое движение).
        x_linear_acceleration = (self.U1 / self.m) * (cos_phi * sin_theta * cos_psi + sin_phi * sin_psi)
        y_linear_acceleration = (self.U1 / self.m) * (cos_phi * sin_theta * sin_psi - sin_phi * cos_psi)
        z_linear_acceleration = (self.U1 / self.m) * (cos_phi * cos_theta) - self.g  # гравитация вычитается

        # ── 6. Интегрирование линейных скоростей (Эйлер + демпфирование) ─────
        self.x_velocity += (x_linear_acceleration - self.demph_linear * self.x_velocity) * self.dt
        self.y_velocity += (y_linear_acceleration - self.demph_linear * self.y_velocity) * self.dt
        self.z_velocity += (z_linear_acceleration - self.demph_linear * self.z_velocity) * self.dt

        # ── 7. Интегрирование координат ───────────────────────────────────────
        self.x += self.x_velocity * self.dt
        self.y += self.y_velocity * self.dt
        self.z += self.z_velocity * self.dt

        # Земля (z = 0): коптер не может уйти под поверхность
        if self.z < 0:
            self.z = 0.0
            self.z_velocity = 0.0  # гасим вертикальную скорость при касании

        # ── 8. Обновление кольцевого буфера истории ───────────────────────────
        self.x_history.append(self.x)
        self.y_history.append(self.y)
        self.z_history.append(self.z)

        # Вытесняем самую старую точку, если буфер переполнен
        if len(self.x_history) > self.history_length:
            self.x_history.pop(0)
            self.y_history.pop(0)
            self.z_history.pop(0)

        return self.get_state()

    def get_state(self) -> dict:
        """
        Вернуть снимок текущего состояния коптера.

        Возвращаемый словарь:
            'position'       : (x, y, z)               — координаты, м
            'velocity'       : (vx, vy, vz)             — скорости, м/с
            'angles'         : (phi, theta, psi)         — углы, рад
            'angles_velocity': (dphi, dtheta, dpsi)      — угловые скорости, рад/с
            'controls'       : (U1, U2, U3, U4)          — упр. воздействия
        """
        return {
            'position':        (self.x, self.y, self.z),
            'velocity':        (self.x_velocity, self.y_velocity, self.z_velocity),
            'angles':          (self.phi, self.theta, self.psi),
            'angles_velocity': (self.phi_velocity, self.theta_velocity, self.psi_velocity),
            'controls':        (self.U1, self.U2, self.U3, self.U4),
        }


class CopterSimulator:
    """
    Интерактивный симулятор полёта квадрокоптера с визуализацией.

    Компоновка окна (2×2 subplot):
        [221] 3D-траектория     [222] Углы ориентации
        [223] Координаты x,y,z  [224] Управляющие воздействия

    Управление (клавиатура):
        ↑ / ↓   — тяга (вверх / вниз)
        A / D   — крен (влево / вправо)
        W / S   — тангаж (вперёд / назад)
        Q / E   — рыскание (поворот ↺ / ↻)
        SPACE   — сброс состояния
        P       — пауза / продолжение
        ESC     — выход
    """

    def __init__(self):
        self.copter = Copter()
        self.running = True   # флаг работы симуляции
        self.paused  = False  # флаг паузы

        # Множество клавиш, удерживаемых в данный момент.
        # Используется set, чтобы одновременно нажатые клавиши
        # не конфликтовали и обрабатывались независимо.
        self.keys_pressed: set[str] = set()

        self._setup_plots()

        # Привязка обработчиков клавиатуры к canvas matplotlib
        self.fig.canvas.mpl_connect('key_press_event',   self._on_key_press)
        self.fig.canvas.mpl_connect('key_release_event', self._on_key_release)

    def _setup_plots(self):
        """Инициализация фигуры, осей и элементов графиков."""
        self.fig = plt.figure(figsize=(14, 10))
        self.fig.canvas.manager.set_window_title('Квадрокоптер')

        # Отключение встроенных горячих клавиш matplotlib,
        # чтобы они не перехватывали нажатия, используемые для управления.
        for key in ('fullscreen', 'grid', 'home', 'back', 'forward', 'pan', 'zoom', 'quit', 'save'):
            plt.rcParams[f'keymap.{key}'] = []

        # ── 3D график траектории ──────────────────────────────────────────────
        self.ax3d = self.fig.add_subplot(221, projection='3d')
        self.ax3d.set_title('Траектория')
        self.ax3d.set_xlabel('X, m')
        self.ax3d.set_ylabel('Y, m')
        self.ax3d.set_zlabel('Z, m')
        self.ax3d.set_xlim(-5, 5)
        self.ax3d.set_ylim(-5, 5)
        self.ax3d.set_zlim(-5, 5)
        self.ax3d.grid(True, alpha=0.3)

        # Линия прошлой траектории (синяя, полупрозрачная)
        self.trajectory_line, = self.ax3d.plot([], [], [], 'b-', linewidth=0.5, alpha=0.5)
        # Текущая позиция (красная точка)
        self.position_point,  = self.ax3d.plot([], [], [], 'ro', markersize=8)
        # Вектор курсового направления (красная линия по курсу и тангажу)
        self.direction_line,  = self.ax3d.plot([], [], [], 'r-', linewidth=2)

        # ── График углов ориентации ───────────────────────────────────────────
        self.ax_angles = self.fig.add_subplot(222)
        self.ax_angles.set_title('Углы ориентации коптера в пространстве')
        self.ax_angles.set_xlabel('Время, с')
        self.ax_angles.set_ylabel('Угол, рад')
        self.ax_angles.grid(True, alpha=0.3)
        self.phi_line,   = self.ax_angles.plot([], [], 'r-', label='Крен (φ)')
        self.theta_line, = self.ax_angles.plot([], [], 'g-', label='Тангаж (θ)')
        self.psi_line,   = self.ax_angles.plot([], [], 'b-', label='Рыскание (ψ)')
        self.ax_angles.legend(loc='upper right', fontsize=8)
        self.ax_angles.set_ylim(-1, 1)

        # ── График координат ──────────────────────────────────────────────────
        self.ax_pos = self.fig.add_subplot(223)
        self.ax_pos.set_title('Координаты')
        self.ax_pos.set_xlabel('Время, с')
        self.ax_pos.set_ylabel('Координата, м')
        self.ax_pos.grid(True, alpha=0.3)
        self.x_line, = self.ax_pos.plot([], [], 'r-', label='X')
        self.y_line, = self.ax_pos.plot([], [], 'g-', label='Y')
        self.z_line, = self.ax_pos.plot([], [], 'b-', label='Z')
        self.ax_pos.legend(loc='upper right', fontsize=8)

        # ── График управляющих воздействий ────────────────────────────────────
        self.ax_controls = self.fig.add_subplot(224)
        self.ax_controls.set_title('Управляющие воздействия')
        self.ax_controls.set_xlabel('Время, с')
        self.ax_controls.set_ylabel('U')
        self.ax_controls.grid(True, alpha=0.3)
        self.U1_line, = self.ax_controls.plot([], [], 'r-', label='U1 (тяга)')
        self.U2_line, = self.ax_controls.plot([], [], 'g-', label='U2 (крен)')
        self.U3_line, = self.ax_controls.plot([], [], 'b-', label='U3 (тангаж)')
        self.U4_line, = self.ax_controls.plot([], [], 'm-', label='U4 (рыскание)')
        self.ax_controls.legend(loc='upper right', fontsize=8)

        # ── Информационный текстовый блок (позиция, углы, команды) ───────────
        self.info_text = self.fig.text(
            0.02, 0.98, '', fontsize=9, verticalalignment='top',
            fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5)
        )

        # ── Кольцевые буферы данных для графиков ─────────────────────────────
        # Аналог history_length в Copter, но для временны́х рядов графиков.
        self.max_history = 500
        self.time_history:    list[float] = []
        self.phi_history:     list[float] = []
        self.theta_history:   list[float] = []
        self.psi_history:     list[float] = []
        self.x_history_plot:  list[float] = []
        self.y_history_plot:  list[float] = []
        self.z_history_plot:  list[float] = []
        self.U1_history:      list[float] = []
        self.U2_history:      list[float] = []
        self.U3_history:      list[float] = []
        self.U4_history:      list[float] = []

    def _on_key_press(self, event):
        """Зарегистрировать нажатие клавиши и обработать одноразовые команды."""
        key = event.key.lower()
        self.keys_pressed.add(key)  # для непрерывного управления (тяга, углы)

        # Сброс по пробелу — возвращает коптер в начальное состояние
        if key == ' ':
            self.copter.reset()
            self._clear_history()

        # Пауза / продолжение по 'p'
        if key == 'p':
            self.paused = not self.paused

        # Выход по ESC — останавливает симуляцию и закрывает окно
        if key == 'escape':
            self.running = False
            plt.close(self.fig)

    def _on_key_release(self, event):
        """Убрать клавишу из множества при её отпускании."""
        key = event.key.lower()
        self.keys_pressed.discard(key)  # discard безопасен: не бросает KeyError

    def _clear_history(self):
        """Очистить все буферы истории (вызывается при сбросе состояния)."""
        self.time_history   = []
        self.phi_history    = []
        self.theta_history  = []
        self.psi_history    = []
        self.x_history_plot = []
        self.y_history_plot = []
        self.z_history_plot = []
        self.U1_history     = []
        self.U2_history     = []
        self.U3_history     = []
        self.U4_history     = []

    def _process_controls(self):
        """
        Перевести текущее состояние клавиш в управляющие воздействия.

        Логика:
          • U1 отсчитывается от тяги висения (m*g), чтобы нейтральное
            положение соответствовало висению, а не падению.
          • U2–U4 задаются как ±max, пока клавиша удерживается.
            Момент подаётся непрерывно каждый кадр — угловая скорость
            накапливается постепенно, что даёт плавное вращение.
          • Если противоположные клавиши нажаты одновременно — U = 0.
        """
        copter = self.copter
        U1_base = copter.m * copter.g  # тяга висения

        # Тяга: стрелка ↑ — набор высоты, ↓ — снижение
        U1 = U1_base
        if 'up'   in self.keys_pressed: U1 += copter.U1_delta * 0.5
        if 'down' in self.keys_pressed: U1 -= copter.U1_delta * 0.3

        # Крен (Roll): A — накренить влево (U2 < 0), D — вправо (U2 > 0)
        U2 = 0.0
        if 'a' in self.keys_pressed: U2 -= copter.U2_max
        if 'd' in self.keys_pressed: U2 += copter.U2_max

        # Тангаж (Pitch): W — нос вниз/вперёд (U3 < 0), S — нос вверх/назад
        U3 = 0.0
        if 'w' in self.keys_pressed: U3 -= copter.U3_max
        if 's' in self.keys_pressed: U3 += copter.U3_max

        # Рыскание (Yaw): Q — поворот влево, E — поворот вправо
        U4 = 0.0
        if 'q' in self.keys_pressed: U4 -= copter.U4_max
        if 'e' in self.keys_pressed: U4 += copter.U4_max

        copter.set_controls(U1, U2, U3, U4)

    def _update_info(self, state: dict):
        """Обновить текстовый блок с текущими значениями состояния."""
        x, y, z         = state['position']
        phi, theta, psi = state['angles']
        U1, U2, U3, U4  = state['controls']

        info = (
            f"Позиция: X={x:6.2f} Y={y:6.2f} Z={z:6.2f} м\n"
            f"Углы:  φ={phi:6.3f} θ={theta:6.3f} ψ={psi:6.3f} рад\n"
            f"U1={U1:7.2f} U2={U2:7.4f} U3={U3:7.4f} U4={U4:7.4f}\n"
            f"Управление: ↑/↓-тяга, A/D-крен, W/S-тангаж, Q/E-рыскание\n"
            f"Пробел-сброс, P-пауза, ESC-выход"
        )
        self.info_text.set_text(info)

    def _update_plots(self, state: dict, frame: int):
        """
        Обновить все элементы графиков для текущего кадра анимации.

        Параметры:
            state — словарь состояния (из Copter.get_state)
            frame — номер кадра (используется для вычисления модельного времени)

        Возвращает список изменённых Artist-объектов (blit-оптимизация).
        """
        x, y, z         = state['position']
        phi, theta, psi = state['angles']
        U1, U2, U3, U4  = state['controls']

        # Модельное время: кадр × шаг интегрирования
        current_time = frame * self.copter.dt
        # Добавляем текущие значения в буферы истории
        self.time_history.append(current_time)
        self.phi_history.append(phi)
        self.theta_history.append(theta)
        self.psi_history.append(psi)
        self.x_history_plot.append(x)
        self.y_history_plot.append(y)
        self.z_history_plot.append(z)
        self.U1_history.append(U1)
        self.U2_history.append(U2)
        self.U3_history.append(U3)
        self.U4_history.append(U4)

        # Удаление самого старого элемента при переполнении буфера
        if len(self.time_history) > self.max_history:
            self.time_history.pop(0)
            self.phi_history.pop(0)
            self.theta_history.pop(0)
            self.psi_history.pop(0)
            self.x_history_plot.pop(0)
            self.y_history_plot.pop(0)
            self.z_history_plot.pop(0)
            self.U1_history.pop(0)
            self.U2_history.pop(0)
            self.U3_history.pop(0)
            self.U4_history.pop(0)

        # ── 3D-траектория ─────────────────────────────────────────────────────
        self.trajectory_line.set_data(self.copter.x_history, self.copter.y_history)
        self.trajectory_line.set_3d_properties(self.copter.z_history)

        # Текущая позиция (красная точка)
        self.position_point.set_data([x], [y])
        self.position_point.set_3d_properties([z])

        # Вектор направления: от текущей позиции вдоль курса с учётом тангажа
        arrow_length = 0.5
        x2 = x + arrow_length * np.cos(psi) * np.cos(theta)
        y2 = y + arrow_length * np.sin(psi) * np.cos(theta)
        z2 = z + arrow_length * np.sin(theta)
        self.direction_line.set_data([x, x2], [y, y2])
        self.direction_line.set_3d_properties([z, z2])

        # Автомасштабирование 3D оси с полем margin вокруг траектории
        margin = 2
        all_x = self.copter.x_history + [x]
        all_y = self.copter.y_history + [y]
        all_z = self.copter.z_history + [z]

        if all_x:
            self.ax3d.set_xlim(min(all_x) - margin, max(all_x) + margin)
            self.ax3d.set_ylim(min(all_y) - margin, max(all_y) + margin)
            # Нижняя граница Z зафиксирована на 0 (земля)
            self.ax3d.set_zlim(0, max(max(all_z) + margin, 5))

        # ── График углов ─────────────────────────────────────────────────────
        self.phi_line.set_data(self.time_history, self.phi_history)
        self.theta_line.set_data(self.time_history, self.theta_history)
        self.psi_line.set_data(self.time_history, self.psi_history)
        if self.time_history:
            # Сдвигаем окно по X; autoscale_view обновляет Y автоматически
            self.ax_angles.set_xlim(self.time_history[0], self.time_history[-1])
            self.ax_angles.relim()
            self.ax_angles.autoscale_view(scalex=False, scaley=True)

        # ── График координат ──────────────────────────────────────────────────
        self.x_line.set_data(self.time_history, self.x_history_plot)
        self.y_line.set_data(self.time_history, self.y_history_plot)
        self.z_line.set_data(self.time_history, self.z_history_plot)
        if self.time_history:
            self.ax_pos.set_xlim(self.time_history[0], self.time_history[-1])
            self.ax_pos.relim()
            self.ax_pos.autoscale_view(scalex=False, scaley=True)

        # ── График управляющих воздействий ────────────────────────────────────
        self.U1_line.set_data(self.time_history, self.U1_history)
        self.U2_line.set_data(self.time_history, self.U2_history)
        self.U3_line.set_data(self.time_history, self.U3_history)
        self.U4_line.set_data(self.time_history, self.U4_history)
        if self.time_history:
            self.ax_controls.set_xlim(self.time_history[0], self.time_history[-1])
            self.ax_controls.relim()
            self.ax_controls.autoscale_view(scalex=False, scaley=True)

        # Возвращаем None — blit отключён, matplotlib перерисует всё окно целиком
        return []

    def animate(self, frame: int):
        """
        Колбэк FuncAnimation: вызывается каждые ~30 мс.

        Если симуляция не на паузе — обрабатывает клавиши, вычисляет шаг
        физики и обновляет графики. При паузе возвращает пустой список
        (ничего не перерисовывается).
        """
        if not self.paused and self.running:
            self._process_controls()
            state = self.copter.step()
            self._update_info(state)
            return self._update_plots(state, frame)
        return []

    def run(self):
        """Запустить симулятор: вывести инструкцию и запустить цикл анимации."""
        print("=" * 60)
        print("СИМУЛЯТОР КВАДРОКОПТЕРА")
        print("=" * 60)
        print("\nУправление:")
        print("  ↑ / ↓       - Тяга (вверх / вниз)")
        print("  A / D       - Крен (влево / вправо)")
        print("  W / S       - Тангаж (вперёд / назад)")
        print("  Q / E       - Рыскание (поворот влево / вправо)")
        print("\nДополнительно:")
        print("  SPACE       - Сброс на нулевую высоту")
        print("  P           - Пауза / продолжение")
        print("  ESC         - Выход")
        print("=" * 60)

        # interval=30 мс ≈ 33 кадра/с
        # blit=False — необходимо, чтобы корректно работали set_xlim/relim/autoscale_view;
        # при blit=True оси не входят в список Artist и не перерисовываются.
        self.ani = FuncAnimation(self.fig, self.animate, interval=30, blit=False)
        plt.tight_layout()
        plt.show()


def main():
    """Точка входа: создать симулятор и запустить его."""
    simulator = CopterSimulator()
    simulator.run()


if __name__ == '__main__':
    main()