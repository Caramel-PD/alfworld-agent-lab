"""Let a beginner interact with one real game by choosing action numbers."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent_base import AlfworldEnv


def main():
    env = AlfworldEnv(max_games=1, seed=42)
    try:
        env.reset_next()
        print("\n真实 ALFWorld 文字环境。输入动作编号执行，输入 q 退出。")
        print("先看任务目标，再观察动作执行后文字和可选动作有什么变化。")
        print("\n" + env.obs)
        while True:
            print(f"\n任务：{env.task_desc}\n步数：{env.moves}/{env.max_steps}")
            for i, command in enumerate(env.admissible_commands, 1):
                print(f"  {i:2d}. {command}")
            choice = input("动作编号（q 退出）：").strip()
            if choice.lower() == "q":
                break
            if not choice.isdigit() or not 1 <= int(choice) <= len(env.admissible_commands):
                print("请输入列表中的编号。")
                continue
            action = env.admissible_commands[int(choice) - 1]
            obs, done, won = env.step(action)
            print(f"\n执行：{action}\n{obs}")
            if done:
                print("任务成功！" if won else "本次结束，可以重新打开再试。")
                break
    finally:
        env.close()


if __name__ == "__main__":
    main()
