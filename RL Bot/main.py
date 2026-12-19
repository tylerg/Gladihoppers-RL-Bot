import subprocess
import time
import os
from datetime import datetime
import cv2
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

class GladihoppersEnv(gym.Env):
    def __init__(self):
        super(GladihoppersEnv, self).__init__()
        
        # The action is [movement, combat], with zero meaning no input.
        self.action_space = spaces.MultiDiscrete([3, 7])
        
        # Observation space: downscaled game screen for the neural network
        self.observation_space = spaces.Box(low=0, high=255, shape=(128, 128, 3), dtype=np.uint8)
        
        self.move_coords = {
            1: (436, 908),  # Move right
            2: (236, 908),  # Move left
        }
        self.combat_coords = {
            1: (2222, 900),  # Punch
            2: (1736, 908),  # Jab
            3: (1938, 708),  # Attack up
            4: (1936, 908),  # Attack down
            5: (2136, 708),  # Switch stance
            6: (2136, 508),  # Chuck spear
        }
        
        self.prev_left_health = 1.0
        self.prev_right_health = 1.0

        self.max_left_red = None
        self.max_right_red = None

    def step(self, action):
        move_action, combat_action = action

        # Execute movement and combat independently so both can happen in one step.
        if move_action != 0:
            mx, my = self.move_coords[int(move_action)]
            subprocess.run(['adb', 'shell', 'input', 'tap', str(mx), str(my)])

        if combat_action != 0:
            cx, cy = self.combat_coords[int(combat_action)]
            subprocess.run(['adb', 'shell', 'input', 'tap', str(cx), str(cy)])

        # Attacks need more time for their animation than movement or no-op steps.
        time.sleep(0.25 if combat_action != 0 else 0.05)
        
        # 2. Capture state
        frame = self._get_screen()
        self._get_distance_from_torsos(frame)
        
        # 3. Calculate health percentages
        current_left_pixels = self._get_health_pixels(frame, 'left')
        current_right_pixels = self._get_health_pixels(frame, 'right')

        # Update the baseline when the UI finishes loading or a new bar appears.
        if self.max_left_red is None or current_left_pixels > self.max_left_red:
            self.max_left_red = current_left_pixels
        if self.max_right_red is None or current_right_pixels > self.max_right_red:
            self.max_right_red = current_right_pixels

        # Prevent division by zero if the mask fails entirely
        left_health = current_left_pixels / self.max_left_red if self.max_left_red > 0 else 0
        right_health = current_right_pixels / self.max_right_red if self.max_right_red > 0 else 0
        print(f"left_health: {left_health:.4f}, right_health: {right_health:.4f}")
        
        # 4. Reward function: Damage dealt minus damage taken
        damage_dealt = self.prev_right_health - right_health
        damage_taken = self.prev_left_health - left_health
        # Wrap in float() to ensure it's a native Python float
        reward = float(damage_dealt - damage_taken) 
        
        self.prev_left_health = left_health
        self.prev_right_health = right_health
        
        # 5. Check terminal state
        terminated = bool(left_health <= 0.05 or right_health <= 0.05)
        truncated = False
        
        # Resize frame for the RL model's observation
        state = cv2.resize(frame, (128, 128))
        
        return state, reward, terminated, truncated, {}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # TODO: Add ADB taps here to click "Rematch" or navigate the UI
        # subprocess.run(['adb', 'shell', 'input', 'tap', 'REMATCH_X', 'REMATCH_Y'])
        time.sleep(2) # Wait for the new match to load
        
        frame = self._get_screen()
        self.max_left_red = self._get_health_pixels(frame, 'left')
        self.max_right_red = self._get_health_pixels(frame, 'right')
        self.prev_left_health = 1.0 if self.max_left_red else 0
        self.prev_right_health = 1.0 if self.max_right_red else 0
        
        state = cv2.resize(frame, (128, 128))
        return state, {}

    def _get_screen(self):
        # Pulls the screen directly into a numpy array without saving to disk
        pipe = subprocess.Popen(['adb', 'exec-out', 'screencap', '-p'], stdout=subprocess.PIPE)
        image_bytes = pipe.stdout.read()
        
        # Decode the image bytes into an OpenCV BGR format
        frame = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
        return frame

    def _get_distance_from_torsos(self, frame):
        """Estimate the horizontal distance between the two active fighters."""
        torso_crop = frame[300:550, :]
        gray = cv2.cvtColor(torso_crop, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY_INV)
        
        cv2.imwrite("debug_torso_crop.jpg", torso_crop)
        cv2.imwrite("debug_torso_mask.jpg", mask)

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        center_x_positions = []
        for contour in contours:
            if cv2.contourArea(contour) <= 400:
                continue

            moments = cv2.moments(contour)
            if moments["m00"] != 0:
                center_x_positions.append(int(moments["m10"] / moments["m00"]))

        if len(center_x_positions) < 2:
            return 0

        player_x = max(center_x_positions)
        enemy_candidates = [
            x for x in center_x_positions if x < player_x - 50
        ]
        if not enemy_candidates:
            return 0

        return player_x - max(enemy_candidates)

    def _get_health_pixels(self, frame, side):
        #  existing crop coordinates
        if side == 'left':
            crop = frame[58:77, 121:531] 
        else:
            crop = frame[58:77, 1895:2305]

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        
        # HSV bounds
        lower_red1 = np.array([0, 120, 70])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([160, 120, 70])
        upper_red2 = np.array([180, 255, 255])
        
        mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
        red_mask = mask1 | mask2
        
        # TEMPORARY DEBUG: Save the masks to see what the computer sees
        cv2.imwrite(f"debug_{side}_crop.jpg", crop)
        cv2.imwrite(f"debug_{side}_mask.jpg", red_mask)

        
        # Return the absolute number of red pixels
        return np.sum(red_mask == 255)
    
if __name__ == "__main__":
    env = GladihoppersEnv()
    check_env(env)

    load_model = False
    load_path = "ppo_gladihoppers_v1"
    checkpoint_exists = os.path.exists(load_path + ".zip")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = f"ppo_gladihoppers_{timestamp}"

    if load_model and checkpoint_exists:
        print(f"Loading existing model from {load_path}.zip...")
        model = PPO.load(load_path, env=env)
        loaded_existing_model = True
    else:
        if load_model:
            print(f"No checkpoint found at {load_path}.zip; starting a fresh model...")
        else:
            print("Initializing a fresh PPO model...")
        model = PPO("CnnPolicy", env, verbose=1, tensorboard_log="./gladihoppers_tensorboard/")
        loaded_existing_model = False

    print(f"Beginning training loop... (Press Ctrl+C to stop and save to {save_path}.zip)")
    try:
        model.learn(
            total_timesteps=1000000,
            reset_num_timesteps=not loaded_existing_model,
        )
    except KeyboardInterrupt:
        print("\nTraining manually interrupted. Initiating save...")
    finally:
        model.save(save_path)
        print(f"Model saved to {save_path}.zip")
        env.close()