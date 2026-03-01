import RPi.GPIO as GPIO
import time
import cv2  # OpenCV for video processing
import numpy as np
from picamera2 import Picamera2  # Import for Raspberry Pi Camera

# --- 1. RASPBERRY PI HARDWARE CONFIGURATION ---
PAN_SERVO_PIN = 12
TILT_SERVO_PIN = 13
LASER_PIN = 18

PWM_FREQ = 50
PAN_CENTER = 90
TILT_CENTER = 90

# Camera/Display Settings
PREVIEW_SIZE = (640, 480)  # Resolution for the video stream
WINDOW_NAME = 'Mosquito Destroyer Tracking'

# Global variables for PWM control (will be initialized in run_pi_targeting_system)
pan_pwm = None
tilt_pwm = None


# --- 2. SERVO CONTROL UTILITY (Retained and Calibrated) ---
def angle_to_duty_cycle(angle):
    """Converts 0-180 angle to PWM duty cycle, using a corrected offset (2.2)."""
    # Clip angle for safety
    angle = max(20, min(160, angle))
    # Standard Hobby Servo PWM calculation
    return (angle / 18.0) + 2.2


def set_servo_angle(pwm_object, angle, delay=0.01):
    """Sets the duty cycle for a servo and pauses briefly."""
    duty = angle_to_duty_cycle(angle)
    pwm_object.ChangeDutyCycle(duty)
    time.sleep(delay)
    pwm_object.ChangeDutyCycle(0)


# --- 3. MOSQUITO DETECTOR PARAMETERS (Calibration Constants) ---
KNOWN_DISTANCE_CM = 50.0  # Reference distance for calibration
KNOWN_WIDTH_CM = 0.1  # Average mosquito width (1 mm)
# Example calculation of focal length: 20 pixels wide at 50 cm
FOCAL_LENGTH_PIXELS = (20 * KNOWN_DISTANCE_CM) / KNOWN_WIDTH_CM
MAX_DETECTION_DISTANCE_CM = 200  # Target distance limit

MIN_MOSQUITO_AREA = 5  # Filter out noise
MAX_MOSQUITO_AREA = 500  # Filter out large objects

MOTION_THRESHOLD_VALUE = 20  # Sensitivity for motion detection

# --- 4. HARDWARE/PIXEL MAPPING PARAMETERS ---
# These bounds define the usable angular range of your pan/tilt mirrors.
MIN_SERVO_X_ANGLE = 45
MAX_SERVO_X_ANGLE = 135
MIN_SERVO_Y_ANGLE = 45
MAX_SERVO_Y_ANGLE = 135


# --- 5. DETECTOR CLASS (CORRECTED CONSTRUCTOR) ---
class PiMosquitoDetector:
    # --- ERROR FIXED: Constructor changed from _init_ to __init__ ---
    def __init__(self):
        self.known_width = KNOWN_WIDTH_CM
        self.focal_length = FOCAL_LENGTH_PIXELS
        self.max_detection_distance = MAX_DETECTION_DISTANCE_CM
        self.min_area = MIN_MOSQUITO_AREA
        self.max_area = MAX_MOSQUITO_AREA
        self.threshold_value = MOTION_THRESHOLD_VALUE

    def distance_to_camera(self, w):
        """Calculates distance based on apparent width (w) in pixels."""
        if w > 0:
            return (self.known_width * self.focal_length) / w
        return 0

    def process_frame(self, prev_gray, frame):
        """
        Processes the frame using motion detection and size/distance filtering
        to find the best (closest) mosquito.
        """
        # Convert BGR frame to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        # Motion detection: Calculate difference from the previous frame
        frame_diff = cv2.absdiff(prev_gray, gray)
        _, thresh = cv2.threshold(frame_diff, self.threshold_value, 255, cv2.THRESH_BINARY)

        # Morphological operations to clean up noise
        kernel = np.ones((3, 3), np.uint8)
        thresh = cv2.dilate(thresh, kernel, iterations=2)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        target_center = None
        target_distance = None
        min_distance_found = float('inf')

        # Iterate through all detected contours (moving objects)
        for contour in contours:
            area = cv2.contourArea(contour)
            x, y, w, h = cv2.boundingRect(contour)

            if self.min_area < area < self.max_area:  # Size filter
                distance = self.distance_to_camera(w)

                if 0 < distance <= self.max_detection_distance:  # Distance filter

                    if distance < min_distance_found:  # Closest target priority
                        min_distance_found = distance
                        target_center = (x + w // 2, y + h // 2)
                        target_distance = distance

                    # Draw bounding box for potential mosquitoes
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 1)
                    cv2.putText(frame, f"Mosq: {distance:.2f}cm", (x, y - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

            elif area >= self.max_area:  # Draw red box for large objects
                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 1)

        # Return the frame with annotations, the best target's details, and the current grayscale frame
        return frame, target_center, target_distance, gray

    # --- 6. TARGETING & MAPPING LOGIC ---


def map_pixel_to_servo_angle(pixel_x, pixel_y, frame_w, frame_h):
    """
    Maps pixel coordinates (0 to width/height) to servo angles
    (MIN_ANGLE to MAX_ANGLE) using interpolation.
    """
    # X-axis mapping (Pan)
    servo_x = np.interp(pixel_x, [0, frame_w], [MIN_SERVO_X_ANGLE, MAX_SERVO_X_ANGLE])

    # Y-axis mapping (Tilt) - Assuming higher angle means lower position in the frame
    servo_y = np.interp(pixel_y, [0, frame_h], [MIN_SERVO_Y_ANGLE, MAX_SERVO_Y_ANGLE])

    # Ensure angles are within valid servo range
    servo_x = int(np.clip(servo_x, 0, 180))
    servo_y = int(np.clip(servo_y, 0, 180))

    return servo_x, servo_y


# --- 7. MAIN EXECUTION LOOP (INTEGRATING PICAMERA2) ---
def run_pi_targeting_system():
    global pan_pwm, tilt_pwm  # Use global variables for PWM objects
    picam2 = None  # Initialize camera object

    # --- Initialize Hardware ---
    try:
        GPIO.setmode(GPIO.BCM)
        GPIO.setup([PAN_SERVO_PIN, TILT_SERVO_PIN, LASER_PIN], GPIO.OUT)

        pan_pwm = GPIO.PWM(PAN_SERVO_PIN, PWM_FREQ)
        tilt_pwm = GPIO.PWM(TILT_SERVO_PIN, PWM_FREQ)
        pan_pwm.start(0)
        tilt_pwm.start(0)

        # Center Servos and Turn Laser OFF
        set_servo_angle(pan_pwm, PAN_CENTER, delay=0.5)
        set_servo_angle(tilt_pwm, TILT_CENTER, delay=0.5)
        GPIO.output(LASER_PIN, GPIO.LOW)
        print("Hardware initialized: Servos centered, Laser OFF.")

        # --- Initialize Picamera2 and Detector ---
        picam2 = Picamera2()

        # Configure for Video/Preview in BGR format for OpenCV
        config = picam2.create_video_configuration(
            main={"size": PREVIEW_SIZE, "format": "BGR888"}
        )
        picam2.configure(config)

        picam2.start()
        time.sleep(1)  # Camera warm-up time

        frame_width, frame_height = PREVIEW_SIZE
        detector = PiMosquitoDetector()

        # Read initial frame for motion detection setup
        # Capture the frame as a NumPy array
        frame = picam2.capture_array("main")
        if frame is None or frame.size == 0:
            raise IOError("Error: Failed to grab initial frame from Picamera2.")

        prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        prev_gray = cv2.GaussianBlur(prev_gray, (5, 5), 0)

        print("\n--- LASER MOSQUITO TARGETING SYSTEM (Raspberry Pi) ---")
        print(f"Video resolution: {frame_width}x{frame_height}. Press 'q' to quit.")

        # Main loop
        while True:
            # Capture the next frame from Picamera2
            frame = picam2.capture_array("main")
            if frame is None or frame.size == 0:
                # This should not happen in a well-behaved stream, but good for safety
                continue

                # Process the frame (Detection and Tracking Logic)
            processed_frame, target_center, target_distance, current_gray = detector.process_frame(prev_gray,
                                                                                                   frame.copy())
            prev_gray = current_gray  # Update previous frame for next iteration

            if target_center:
                # Target detected: ACTUATE HARDWARE

                # Draw target marker
                cv2.circle(processed_frame, target_center, 10, (0, 0, 255), 3)

                # Map coordinates to angles
                servo_x_angle, servo_y_angle = map_pixel_to_servo_angle(
                    target_center[0], target_center[1], frame_width, frame_height)

                # Move servos
                set_servo_angle(pan_pwm, servo_x_angle)
                set_servo_angle(tilt_pwm, servo_y_angle)

                # Laser ON (FIRE!)
                GPIO.output(LASER_PIN, GPIO.HIGH)
                tracking_status = f"LOCKED @ X:{servo_x_angle}, Y:{servo_y_angle} ({target_distance:.2f}cm). FIRE!"

            else:
                # No target detected: STANDBY (Center mirrors, Laser OFF)
                GPIO.output(LASER_PIN, GPIO.LOW)
                tracking_status = "Scanning/Standby."

            # Display Status
            cv2.putText(processed_frame, tracking_status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.imshow(WINDOW_NAME, processed_frame)
            # Note: Printing inside the loop is CPU intensive, use it sparingly in production
            # print(f"Status: {tracking_status}", end='\r')

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except IOError as e:
        print(f"\nFatal I/O Error: {e}")
    except KeyboardInterrupt:
        print("\nProgram stopped by user (Ctrl+C).")
    except Exception as e:
        print(f"\nAn unexpected error occurred: {e}")

    finally:
        # --- Cleanup ---
        if 'picam2' in locals() and picam2:
            picam2.stop()
        cv2.destroyAllWindows()

        # Reset GPIO pins
        if pan_pwm: pan_pwm.stop()
        if tilt_pwm: tilt_pwm.stop()
        GPIO.cleanup()
        print("\nCleanup complete. Resources released.")


# --- Entry Point ---
if __name__ == "__main__":
    run_pi_targeting_system()