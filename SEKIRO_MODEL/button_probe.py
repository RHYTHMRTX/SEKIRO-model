from __future__ import annotations

import argparse
import time


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--controller-index", type=int, default=0)
    args = parser.parse_args()
    import pygame
    pygame.init()
    pygame.joystick.init()
    if pygame.joystick.get_count() == 0:
        print("No controller found.")
        return
    controller = pygame.joystick.Joystick(args.controller_index)
    controller.init()
    print(f"Controller: {controller.get_name()}")
    print(f"Buttons: {controller.get_numbuttons()} Axes: {controller.get_numaxes()} Hats: {controller.get_numhats()}")
    last_buttons = [False] * controller.get_numbuttons()
    last_hats = [(0, 0)] * controller.get_numhats()
    last_axes = [0.0] * controller.get_numaxes()
    clock = pygame.time.Clock()
    try:
        while True:
            pygame.event.pump()
            for i in range(controller.get_numbuttons()):
                value = controller.get_button(i)
                if value != last_buttons[i]:
                    print(f"btn{i}: {'press' if value else 'release'}")
                    last_buttons[i] = value
            for i in range(controller.get_numhats()):
                value = controller.get_hat(i)
                if value != last_hats[i]:
                    print(f"hat{i}: change {last_hats[i]} -> {value}")
                    last_hats[i] = value
            for i in range(controller.get_numaxes()):
                value = controller.get_axis(i)
                if round(value, 1) != round(last_axes[i], 1):
                    print(f"axis{i}: {value:+.3f} (rounded {value:+.1f})")
                    last_axes[i] = value
            clock.tick(30)
    except KeyboardInterrupt:
        print("\nClean exit.")
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
