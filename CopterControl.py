import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


class Copter:
    """Класс коптера"""

    def __init__(self):
        # Массо-габаритные характеристики
        self.m = 0.429      # масса, кг
        self.l = 0.178      # длина плеча, м
        self.g = 9.81       # ускорение свободного падения, м/с^2
        
        # Коэффициенты аэродинамического демпфирования
        self.demph_linear = 0.1 # линейное
        self.demph_angular = 0.05 # угловое

        # Моменты инерции
        self.x_inertion = 0.0022
        self.y_inertion = 0.0029
        self.z_inertion = 0.0048
        
        # Шаг моделирования
        self.dt = 0.01
        
        # Состояние - координаты
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0
        
        # Состояние - скорости (линейные)
        self.x_velocity = 0.0
        self.y_velocity = 0.0
        self.z_velocity = 0.0
        
        # Состояние - углы ориентации
        self.phi = 0.0      # крен
        self.theta = 0.0    # тангаж
        self.psi = 0.0      # рыскание

        # Ограничение угла
        self.max_angle = np.pi / 4
        
        # Состояние - угловые скорости
        self.phi_velocity = 0.0
        self.theta_velocity = 0.0
        self.psi_velocity = 0.0
        
        # Управляющие воздействия
        self.U1 = self.m * self.g  # общая тяга
        self.U2 = 0.0  # момент крена
        self.U3 = 0.0  # момент тангажа
        self.U4 = 0.0  # момент рыскания
        
        # Величины управляющих воздействий (подобраны экспериментально)
        self.U1_delta = 1.0 * self.m * self.g  # изменение тяги
        self.U2_max = 0.005  # макс. момент крена
        self.U3_max = 0.005  # макс. момент тангажа
        self.U4_max = 0.001  # макс. момент рыскания
        
        # История для отрисовки траектории
        self.history_length = 500
        self.x_history = []
        self.y_history = []
        self.z_history = []

    def reset(self):
        """Сброс состояний"""
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0

        self.x_velocity = 0.0
        self.y_velocity = 0.0
        self.z_velocity = 0.0
         
        self.phi = 0.0
        self.theta = 0.0 
        self.psi = 0.0

        self.phi_velocity = 0.0
        self.theta_velocity = 0.0
        self.psi_velocity = 0.0

        # ИСПРАВЛЕНО: U1 сбрасывается к базовой тяге, а не к 0
        self.U1 = self.m * self.g
        self.U2 = 0.0  
        self.U3 = 0.0  
        self.U4 = 0.0 

        self.x_history = []
        self.y_history = []
        self.z_history = []

    def set_controls(self, U1, U2, U3, U4):
        """Установка управляющих воздействий"""
        self.U1 = max(0, U1)
        self.U2 = np.clip(U2, -self.U2_max, self.U2_max)
        self.U3 = np.clip(U3, -self.U3_max, self.U3_max)
        self.U4 = np.clip(U4, -self.U4_max, self.U4_max)

    def step(self):
        """Шаг моделирования"""
        # Угловые ускорения с учётом гироскопических эффектов (уравнения Эйлера)
        phi_euler = (self.U2 + (self.y_inertion - self.z_inertion) * self.theta_velocity * self.psi_velocity) / self.x_inertion
        theta_euler = (self.U3 + (self.z_inertion - self.x_inertion) * self.phi_velocity * self.psi_velocity) / self.y_inertion
        psi_euler = (self.U4 + (self.x_inertion - self.y_inertion) * self.phi_velocity * self.theta_velocity) / self.z_inertion

        # Интегрирование угловых скоростей с демпфированием
        self.phi_velocity += (phi_euler - self.demph_angular * self.phi_velocity) * self.dt
        self.theta_velocity += (theta_euler - self.demph_angular * self.theta_velocity) * self.dt
        self.psi_velocity += (psi_euler - self.demph_angular * self.psi_velocity) * self.dt

        # Интегрирование углов
        self.phi += self.phi_velocity * self.dt
        self.theta += self.theta_velocity * self.dt
        self.psi += self.psi_velocity * self.dt

        # Ограничение углов крена и тангажа
        self.phi = np.clip(self.phi, -self.max_angle, self.max_angle)
        self.theta = np.clip(self.theta, -self.max_angle, self.max_angle)

        cos_phi = np.cos(self.phi)
        sin_phi = np.sin(self.phi)
        cos_theta = np.cos(self.theta)
        sin_theta = np.sin(self.theta)
        cos_psi = np.cos(self.psi)
        sin_psi = np.sin(self.psi)

        # Линейные ускорения (через матрицу поворота)
        x_linear_acceleration = (self.U1 / self.m) * (cos_phi * sin_theta * cos_psi + sin_phi * sin_psi)
        y_linear_acceleration = (self.U1 / self.m) * (cos_phi * sin_theta * sin_psi - sin_phi * cos_psi)
        z_linear_acceleration = (self.U1 / self.m) * (cos_phi * cos_theta) - self.g

        # Интегрирование линейных скоростей с демпфированием
        self.x_velocity += (x_linear_acceleration - self.demph_linear * self.x_velocity) * self.dt
        self.y_velocity += (y_linear_acceleration - self.demph_linear * self.y_velocity) * self.dt
        self.z_velocity += (z_linear_acceleration - self.demph_linear * self.z_velocity) * self.dt

        # Интегрирование координат
        self.x += self.x_velocity * self.dt
        self.y += self.y_velocity * self.dt
        self.z += self.z_velocity * self.dt

        # Ограничение высоты
        if self.z < 0:
            self.z = 0
            self.z_velocity = 0

        # Сохранение истории
        self.x_history.append(self.x)
        self.y_history.append(self.y)
        self.z_history.append(self.z)

        if len(self.x_history) > self.history_length:
            self.x_history.pop(0)
            self.y_history.pop(0)
            self.z_history.pop(0)

        return self.get_state()
    
    def get_state(self):
        """Возвращает текущее состояние коптера"""
        # ИСПРАВЛЕНО: используем кортежи вместо множеств
        return {
            'position': (self.x, self.y, self.z),
            'velocity': (self.x_velocity, self.y_velocity, self.z_velocity),
            'angles': (self.phi, self.theta, self.psi),
            'angles_velocity': (self.phi_velocity, self.theta_velocity, self.psi_velocity),
            'controls': (self.U1, self.U2, self.U3, self.U4)
        }
    
class CopterSimulator:
    """Класс симулятора полёта коптера"""

    def __init__(self):
        self.copter = Copter()
        self.running = True
        self.paused = False
        self.keys_pressed = set()
        self._setup_plots()
        self.fig.canvas.mpl_connect('key_press_event', self._on_key_press)
        self.fig.canvas.mpl_connect('key_release_event', self._on_key_release)
        

    def _setup_plots(self):
        """Настройка окон графиков"""
        self.fig = plt.figure(figsize=(14,10))
        self.fig.canvas.manager.set_window_title('Квадрокоптер')

        # Отключение встроенных горячих клавиш matplotlib
        plt.rcParams['keymap.fullscreen'] = []
        plt.rcParams['keymap.grid'] = []
        plt.rcParams['keymap.home'] = []
        plt.rcParams['keymap.back'] = []
        plt.rcParams['keymap.forward'] = []
        plt.rcParams['keymap.pan'] = []
        plt.rcParams['keymap.zoom'] = []
        plt.rcParams['keymap.quit'] = []
        plt.rcParams['keymap.save'] = []

        # Трассера полёта квадрокоптера
        self.ax3d = self.fig.add_subplot(221, projection='3d')
        self.ax3d.set_title('Траектория')
        self.ax3d.set_xlabel('X, m')
        self.ax3d.set_ylabel('Y, m')
        self.ax3d.set_zlabel('Z, m')
        self.ax3d.set_xlim(-5, 5)
        self.ax3d.set_ylim(-5, 5)
        self.ax3d.set_zlim(-5, 5)
        self.ax3d.grid(True, alpha=0.3)

        # Элементы траектории
        self.trajectory_line, = self.ax3d.plot([], [], [], 'b-', linewidth=0.5, alpha=0.5)
        self.position_point, = self.ax3d.plot([], [], [], 'ro', markersize=8)
        self.direction_line, = self.ax3d.plot([], [], [], 'r-', linewidth=2)

        # Графики углов
        self.ax_angles = self.fig.add_subplot(222)
        self.ax_angles.set_title('Углы ориентации коптера в пространстве')
        self.ax_angles.set_xlabel('Время, с')
        self.ax_angles.set_ylabel('Угол, рад')
        self.ax_angles.grid(True, alpha=0.3)
        self.phi_line, = self.ax_angles.plot([], [], 'r-', label='Крен (φ)')
        self.theta_line, = self.ax_angles.plot([], [], 'g-', label='Тангаж (θ)')
        self.psi_line, = self.ax_angles.plot([], [], 'b-', label='Рыскание (ψ)')
        self.ax_angles.legend(loc='upper right', fontsize=8)
        self.ax_angles.set_ylim(-1, 1)

        # Графики координат
        self.ax_pos = self.fig.add_subplot(223)
        self.ax_pos.set_title('Координаты')
        self.ax_pos.set_xlabel('Время, с')
        self.ax_pos.set_ylabel('Координата, м')
        self.ax_pos.grid(True, alpha=0.3)
        self.x_line, = self.ax_pos.plot([], [], 'r-', label='X')
        self.y_line, = self.ax_pos.plot([], [], 'g-', label='Y')
        self.z_line, = self.ax_pos.plot([], [], 'b-', label='Z')
        self.ax_pos.legend(loc='upper right', fontsize=8)

        # Графики управляющих воздействий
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
        
        # Текстовая информация
        self.info_text = self.fig.text(
            0.02, 0.98, '', fontsize=9, verticalalignment='top',
            fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5)
        )

        # Данные для графиков
        self.max_history = 500
        self.time_history = []
        self.phi_history = []
        self.theta_history = []
        self.psi_history = []
        self.x_history_plot = []
        self.y_history_plot = []
        self.z_history_plot = []
        self.U1_history = []
        self.U2_history = []
        self.U3_history = []
        self.U4_history = []

    def _on_key_press(self, event):
        """Обработка нажатия клавиши."""
        key = event.key.lower()
        self.keys_pressed.add(key)

        # Сброс по пробелу
        if key == ' ':
            self.copter.reset()
            self._clear_history()

        # Пауза по 'p'
        if key == 'p':
            self.paused = not self.paused

        # Выход по ESC
        if key == 'escape':
            self.running = False
            plt.close(self.fig)

    def _on_key_release(self, event):
        """Обработка отпускания клавиши."""
        key = event.key.lower()
        self.keys_pressed.discard(key)

    def _clear_history(self):
        """Очистка истории графиков."""
        self.time_history = []
        self.phi_history = []
        self.theta_history = []
        self.psi_history = []
        self.x_history_plot = []
        self.y_history_plot = []
        self.z_history_plot = []
        self.U1_history = []
        self.U2_history = []
        self.U3_history = []
        self.U4_history = []

    def _process_controls(self):
        """Обработка управляющих воздействий от клавиш."""
        copter = self.copter

        U1_base = copter.m * copter.g

        # Управление U1 (тяга) - ↑/↓
        U1 = U1_base
        if 'up' in self.keys_pressed:
            U1 += copter.U1_delta * 0.5
        if 'down' in self.keys_pressed:
            U1 -= copter.U1_delta * 0.3

        # Управление U2 (крен) - A/D
        U2 = 0.0
        if 'a' in self.keys_pressed:
            U2 -= copter.U2_max
        if 'd' in self.keys_pressed:
            U2 += copter.U2_max

        # Управление U3 (тангаж) - W/S
        U3 = 0.0
        if 'w' in self.keys_pressed:
            U3 -= copter.U3_max
        if 's' in self.keys_pressed:
            U3 += copter.U3_max

        # Управление U4 (рыскание) - Q/E
        U4 = 0.0
        if 'q' in self.keys_pressed:
            U4 -= copter.U4_max
        if 'e' in self.keys_pressed:
            U4 += copter.U4_max

        copter.set_controls(U1, U2, U3, U4)

    def _update_info(self, state):
        """Обновление текстовой информации."""
        # ИСПРАВЛЕНО: используем правильный ключ 'position'
        x, y, z = state['position']
        phi, theta, psi = state['angles']
        U1, U2, U3, U4 = state['controls']

        info = (
            f"Позиция: X={x:6.2f} Y={y:6.2f} Z={z:6.2f} м\n"
            f"Углы:  φ={phi:6.3f} θ={theta:6.3f} ψ={psi:6.3f} рад\n"
            f"U1={U1:7.2f} U2={U2:7.4f} U3={U3:7.4f} U4={U4:7.4f}\n"
            f"Управление: ↑/↓-тяга, A/D-крен, W/S-тангаж, Q/E-рыскание\n"
            f"Пробел-сброс, P-пауза, ESC-выход"
        )
        self.info_text.set_text(info)

    def _update_plots(self, state, frame):
        """Обновление графиков."""
        # ИСПРАВЛЕНО: используем правильный ключ 'position'
        x, y, z = state['position']
        phi, theta, psi = state['angles']
        U1, U2, U3, U4 = state['controls']

        # ИСПРАВЛЕНО: используем self.copter.dt вместо DT
        current_time = frame * self.copter.dt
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

        # Ограничение длины истории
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

        # 3D траектория
        self.trajectory_line.set_data(self.copter.x_history, self.copter.y_history)
        self.trajectory_line.set_3d_properties(self.copter.z_history)

        # Текущая позиция
        self.position_point.set_data([x], [y])
        self.position_point.set_3d_properties([z])

        # Вектор направления
        arrow_length = 0.5
        x2 = x + arrow_length * np.cos(psi) * np.cos(theta)
        y2 = y + arrow_length * np.sin(psi) * np.cos(theta)
        z2 = z + arrow_length * np.sin(theta)
        self.direction_line.set_data([x, x2], [y, y2])
        self.direction_line.set_3d_properties([z, z2])

        # Автоматическое масштабирование 3D графика
        margin = 2
        all_x = self.copter.x_history + [x]
        all_y = self.copter.y_history + [y]
        all_z = self.copter.z_history + [z]

        if all_x:
            x_min, x_max = min(all_x), max(all_x)
            y_min, y_max = min(all_y), max(all_y)
            z_min, z_max = min(all_z), max(all_z)

            self.ax3d.set_xlim(x_min - margin, x_max + margin)
            self.ax3d.set_ylim(y_min - margin, y_max + margin)
            self.ax3d.set_zlim(0, max(z_max + margin, 5))

        # Графики углов
        self.phi_line.set_data(self.time_history, self.phi_history)
        self.theta_line.set_data(self.time_history, self.theta_history)
        self.psi_line.set_data(self.time_history, self.psi_history)

        if self.time_history:
            self.ax_angles.set_xlim(self.time_history[0], self.time_history[-1])

        # Графики координат
        self.x_line.set_data(self.time_history, self.x_history_plot)
        self.y_line.set_data(self.time_history, self.y_history_plot)
        self.z_line.set_data(self.time_history, self.z_history_plot)

        if self.time_history:
            self.ax_pos.set_xlim(self.time_history[0], self.time_history[-1])

        # Графики управляющих воздействий
        self.U1_line.set_data(self.time_history, self.U1_history)
        self.U2_line.set_data(self.time_history, self.U2_history)
        self.U3_line.set_data(self.time_history, self.U3_history)
        self.U4_line.set_data(self.time_history, self.U4_history)

        if self.time_history:
            self.ax_controls.set_xlim(self.time_history[0], self.time_history[-1])

        # Авто-масштабирование для U1
        if self.U1_history:
            u1_min = min(self.U1_history)
            u1_max = max(self.U1_history)
            self.ax_controls.set_ylim(min(u1_min - 0.1, 0), u1_max + 0.5)

        return [self.trajectory_line, self.position_point, self.direction_line,
                self.phi_line, self.theta_line, self.psi_line,
                self.x_line, self.y_line, self.z_line,
                self.U1_line, self.U2_line, self.U3_line, self.U4_line]

    def animate(self, frame):
        """Функция анимации."""
        if not self.paused and self.running:
            self._process_controls()
            state = self.copter.step()
            self._update_info(state)
            return self._update_plots(state, frame)
        return []

    def run(self):
        """Запуск симулятора."""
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

        self.ani = FuncAnimation(self.fig, self.animate, interval=30, blit=True)
        plt.tight_layout()
        plt.show()


def main():
    """Точка входа."""
    simulator = CopterSimulator()
    simulator.run()


if __name__ == '__main__':
    main()