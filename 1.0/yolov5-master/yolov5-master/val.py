import turtle
import math
from typing import List

# 物理单位缩放比例（1像素 = 1e9米）
SCALE = 1e9

class CelestialBody:
    def __init__(self, name: str, mass: float, x: float, y: float,
                 vx: float, vy: float, color: str) -> None:
        self.name = name
        self.mass = mass
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.ax = 0.0
        self.ay = 0.0
        # 初始化 turtle 对象
        self.turtle = turtle.Turtle()
        self.turtle.shape("circle")
        self.turtle.color(color)
        self.turtle.penup()
        self.turtle.goto(x, y)
        self.turtle.pendown()

    def update(self, dt: float) -> None:
        """使用四阶龙格-库塔法更新位置和速度"""
        x0, y0 = self.x, self.y
        vx0, vy0 = self.vx, self.vy
        ax0, ay0 = self.ax, self.ay

        # RK4 系数计算
        k1_vx = ax0 * dt
        k1_vy = ay0 * dt
        k1_x = vx0 * dt
        k1_y = vy0 * dt

        k2_vx = (ax0 + 0.5 * k1_vx) * dt
        k2_vy = (ay0 + 0.5 * k1_vy) * dt
        k2_x = (vx0 + 0.5 * k1_vx) * dt
        k2_y = (vy0 + 0.5 * k1_vy) * dt

        k3_vx = (ax0 + 0.5 * k2_vx) * dt
        k3_vy = (ay0 + 0.5 * k2_vy) * dt
        k3_x = (vx0 + 0.5 * k2_vx) * dt
        k3_y = (vy0 + 0.5 * k2_vy) * dt

        k4_vx = (ax0 + k3_vx) * dt
        k4_vy = (ay0 + k3_vy) * dt
        k4_x = (vx0 + k3_vx) * dt
        k4_y = (vy0 + k3_vy) * dt

        # 更新速度和位置
        self.vx += (k1_vx + 2*k2_vx + 2*k3_vx + k4_vx) / 6
        self.vy += (k1_vy + 2*k2_vy + 2*k3_vy + k4_vy) / 6
        self.x += (k1_x + 2*k2_x + 2*k3_x + k4_x) / 6
        self.y += (k1_y + 2*k2_y + 2*k3_y + k4_y) / 6
        self.turtle.goto(self.x, self.y)

def compute_gravity(body1: CelestialBody, body2: CelestialBody) -> tuple[float, float]:
    """计算两个天体间的引力"""
    G = 6.67430e-11  # 万有引力常数 (m³·kg⁻¹·s⁻²)
    dx = body2.x - body1.x
    dy = body2.y - body1.y
    distance = math.hypot(dx, dy)
    min_distance = 1e-3  # 防止除以零
    distance = max(distance, min_distance)
    force = G * body1.mass * body2.mass / (distance ** 2)
    angle = math.atan2(dy, dx)
    fx = force * math.cos(angle)
    fy = force * math.sin(angle)
    return fx, fy

def simulate(bodies: List[CelestialBody], dt: float, steps: int) -> None:
    """主模拟循环"""
    window = turtle.Screen()
    window.setup(width=800, height=800)
    window.title("三体运动模拟 (Python 3.11)")
    window.tracer(0)  # 关闭自动刷新

    for step in range(steps):
        # 重置加速度
        for body in bodies:
            body.ax = 0.0
            body.ay = 0.0

        # 计算引力
        for i in range(len(bodies)):
            for j in range(len(bodies)):
                if i != j:
                    fx, fy = compute_gravity(bodies[i], bodies[j])
                    bodies[i].ax += fx / bodies[i].mass
                    bodies[i].ay += fy / bodies[i].mass

        # 更新位置
        for body in bodies:
            body.update(dt)

        # 每10步刷新一次屏幕
        if step % 10 == 0:
            window.update()

    window.mainloop()

if __name__ == "__main__":
    # 初始化三个天体（参数已缩放适应屏幕）
    bodies = [
        CelestialBody("Alpha", 1e30, -100, 0, 0, 50, "red"),
        CelestialBody("Beta", 1e30, 100, 0, 0, -50, "blue"),
        CelestialBody("Gamma", 1e30, 0, 150, -50, 0, "green")
    ]

    # 启动模拟（时间步长0.01秒，总步数2000）
    simulate(bodies, dt=0.01, steps=2000)