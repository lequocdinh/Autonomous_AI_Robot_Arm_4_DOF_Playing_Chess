// MOTOR 1 (A): LOW: COUNTERCLOCKWISE    HIGH: CLOCKWISE - BASE JOINT
// MOTOR 2 (B): LOW: COUNTERCLOCKWISE    HIGH: CLOCKWISE - JOINT 2 (PRIMARY, Left)
// MOTOR 3 (B): LOW: COUNTERCLOCKWISE    HIGH: CLOCKWISE - JOINT 2 (SECONDARY, Right)
// MOTOR 4 (C): LOW: COUNTERCLOCKWISE    HIGH: CLOCKWISE - JOINT 3
// MOTOR 5 (D): LOW: COUNTERCLOCKWISE    HIGH: CLOCKWISE - WRIST JOINT 4

#include <Servo.h>

Servo GripperServo; // Gripper servo

#define GripperServoPin 10

// ── Pin declarations for stepper motor drivers ────────────────────────────────
#define Enable1 A1
#define Enable2 A2
#define Enable3 A3
#define Enable4 A4
#define Enable5 A5

#define StepPulseMotor1 3  // Motor 1 - Joint 1
#define StepPulseMotor2 5  // Motor 2 - Joint 2 Primary
#define StepPulseMotor3 6  // Motor 3 - Joint 2 Secondary
#define StepPulseMotor4 9  // Motor 4 - Joint 3
#define StepPulseMotor5 11 // Motor 5 - Joint 4

#define DirectionMotor1 2
#define DirectionMotor2 4
#define DirectionMotor3 7
#define DirectionMotor4 8
#define DirectionMotor5 12

// // ── Limit sensors (uncomment khi cần) ────────────────────────────────────
// #define Sensor_Stop_Joint_A ...
// #define Sensor_Stop_Joint_B ...
// #define Sensor_Stop_Joint_C ...
// #define Sensor_Stop_Joint_D ...

// int OpticalSensor_Joint_A = 0;
// int OpticalSensor_Joint_B = 0;
// int OpticalSensor_Joint_C = 0;
// int OpticalSensor_Joint_D = 0;

// ── Motor data from parsed command (4 sorted slots: A B C D) ─────────────────
long StepperMotor_Joint_Pulses[4]; // [0]=Max, [1]=Medium1, [2]=Medium2, [3]=Min

// For each sorted slot: primary step pin + optional secondary step pin
int motorStepPulsePrimary[4];     // main physical step pin
int motorStepPulseSecondary[4];   // secondary pin if joint drives two motors (0 = none)
char StepperMotorJointLetters[4]; // letter for debug (A/B/C/D)

// Individual joint pulse counts
long StepperMotorPulse_Joint_A = 0; // Joint 1 - Base
long StepperMotorPulse_Joint_B = 0; // Joint 2 - Shoulder - Motor 2 & 3 together
long StepperMotorPulse_Joint_C = 0; // Joint 3 - Elbow
long StepperMotorPulse_Joint_D = 0; // Joint 4 - Wrist

// Pulse counters for feedback
long pulseCountMax = 0;
long pulseCountMedium1 = 0;
long pulseCountMedium2 = 0;
long pulseCountMin = 0;

String numberBufferString = ""; // Store data transmitted from computer
char Capturefirstinchar = 'A';  // Store inchar[0]

// ── Timing ────────────────────────────────────────────────────────────────────
unsigned long delay_pulse_step = 1000; // microseconds

// ── State ─────────────────────────────────────────────────────────────────────
int Start_mode = 0; // Start pressed once, cannot press again
int Stop_mode = 0;
int Gripper_mode = 0; // Gripper state: 0=Open, 1=Closed

const int GRIPPER_MIN_ANGLE = 0;
const int GRIPPER_MAX_ANGLE = 60;
const int GRIPPER_STEP = 20;       // degrees per iteration
const int GRIPPER_STEP_DELAY = 80; // ms

// ─────────────────────────────────────────────────────────────────────────────
void setup()
{
  Serial.begin(9600);

  GripperServo.attach(GripperServoPin);
  GripperServo.write(GRIPPER_MIN_ANGLE); // Start with gripper open - neutral 0 degrees

  // Enable pins
  pinMode(Enable1, OUTPUT);
  pinMode(Enable2, OUTPUT);
  pinMode(Enable3, OUTPUT);
  pinMode(Enable4, OUTPUT);
  pinMode(Enable5, OUTPUT);

  // Step pins
  pinMode(StepPulseMotor1, OUTPUT);
  pinMode(StepPulseMotor2, OUTPUT);
  pinMode(StepPulseMotor3, OUTPUT);
  pinMode(StepPulseMotor4, OUTPUT);
  pinMode(StepPulseMotor5, OUTPUT);

  // Direction pins
  pinMode(DirectionMotor1, OUTPUT);
  pinMode(DirectionMotor2, OUTPUT);
  pinMode(DirectionMotor3, OUTPUT);
  pinMode(DirectionMotor4, OUTPUT);
  pinMode(DirectionMotor5, OUTPUT);

  // // Limit sensors
  // pinMode(Sensor_Stop_Joint_A, INPUT_PULLUP);
  // pinMode(Sensor_Stop_Joint_B, INPUT_PULLUP);
  // pinMode(Sensor_Stop_Joint_C, INPUT_PULLUP);
  // pinMode(Sensor_Stop_Joint_D, INPUT_PULLUP);

  // Default directions LOW
  digitalWrite(DirectionMotor1, LOW);
  digitalWrite(DirectionMotor2, LOW);
  digitalWrite(DirectionMotor3, LOW);
  digitalWrite(DirectionMotor4, LOW);
  digitalWrite(DirectionMotor5, LOW);

  // All motors disabled until Start command
  digitalWrite(Enable1, HIGH);
  digitalWrite(Enable2, HIGH);
  digitalWrite(Enable3, HIGH);
  digitalWrite(Enable4, HIGH);
  digitalWrite(Enable5, HIGH);
}

// ─────────────────────────────────────────────────────────────────────────────
void loop()
{
  while (Serial.available())
  {
    // Reset pulse counters
    pulseCountMax = 0;
    pulseCountMedium1 = 0;
    pulseCountMedium2 = 0;
    pulseCountMin = 0;

    Parse_Command();

    // Reset numberBufferString here (important!)
    numberBufferString = "";

    // Serial.println("DONE_ACTION");

    // // Send feedback to Python
    // if (isDigit(Capturefirstinchar))
    // {
    //   Serial.println("motorSteps_A: " + String(motorSteps_A));
    //   Serial.println("motorSteps_B: " + String(motorSteps_B));
    //   Serial.println("motorSteps_C: " + String(motorSteps_C));
    //   Serial.println("motorSteps_D: " + String(motorSteps_D));

    //   Serial.println("StepperMotorJointLetters[0]: " + String(StepperMotorJointLetters[0]) + " -- " + String(motorStepPulsePrimary[0]));
    //   Serial.println("StepperMotorJointLetters[1]: " + String(StepperMotorJointLetters[1]) + " -- " + String(motorStepPulsePrimary[1]));
    //   Serial.println("StepperMotorJointLetters[2]: " + String(StepperMotorJointLetters[2]) + " -- " + String(motorStepPulsePrimary[2]));
    //   Serial.println("StepperMotorJointLetters[3]: " + String(StepperMotorJointLetters[3]) + " -- " + String(motorStepPulsePrimary[3]));

    //   Serial.println("pulseCountMax: "     + String(pulseCountMax));
    //   Serial.println("pulseCountMedium1: " + String(pulseCountMedium1));
    //   Serial.println("pulseCountMedium2: " + String(pulseCountMedium2));
    //   Serial.println("pulseCountMin: "     + String(pulseCountMin));
    // }
    // else
    // {
    //   // do nothing
    // }
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// Trapezoidal ramp để khử giật start/stop
unsigned long getRampedDelay(long step_i, long total_steps, unsigned long base_delay)
{
  if (total_steps <= 0)
    return base_delay;

  long ramp = total_steps / 6;
  if (ramp < 8)
    ramp = 8;
  if (ramp > 300)
    ramp = 300;
  if (ramp * 2 > total_steps)
    ramp = total_steps / 2; // ← FIX overlap

  if (step_i <= ramp)
    return base_delay + (base_delay * 5UL / 2UL * (unsigned long)(ramp - step_i)) / (unsigned long)ramp;
  if (step_i >= total_steps - ramp)
    return base_delay + (base_delay * 5UL / 2UL * (unsigned long)(step_i - (total_steps - ramp))) / (unsigned long)ramp;

  return base_delay;
}

// ─────────────────────────────────────────────────────────────────────────────
// Synchronized 4-joint stepper movement using Python's pre-sorted pulse arrangement
// Handles commands like: "M120+D98-A67+C38-B100-D" where pulses are sorted max to min
void Handle_Motors_Sorted()
{
  // Get the maximum pulse count (first motor in Python's sorted command)
  long maxPulses = StepperMotor_Joint_Pulses[0];

  if (maxPulses == 0)
  {
    Serial.println("DONE_MOTOR_NOT_MOVING_ACTION");
    return;
  }

  // Calculate sync ratios for slots 1, 2, 3
  float ratio_medium1 = (StepperMotor_Joint_Pulses[1] > 0)
                            ? (float)maxPulses / (float)StepperMotor_Joint_Pulses[1]
                            : 0.0f;
  float ratio_medium2 = (StepperMotor_Joint_Pulses[2] > 0)
                            ? (float)maxPulses / (float)StepperMotor_Joint_Pulses[2]
                            : 0.0f;
  float ratio_min = (StepperMotor_Joint_Pulses[3] > 0)
                        ? (float)maxPulses / (float)StepperMotor_Joint_Pulses[3]
                        : 0.0f;

  // Step counters
  long step_counter_medium1 = 0;
  long step_counter_medium2 = 0;
  long step_counter_min = 0;

  // Position accumulators
  float current_pos_medium1 = 0.0f;
  float current_pos_medium2 = 0.0f;
  float current_pos_min = 0.0f;

  // ── Main synchronized loop ──────────────────────────────────────────────────
  for (long i = 1; i <= maxPulses; i++)
  {
    // ── HIGH phase ─────────────────────────────────────────────────────────────

    // Slot 0 - Max (sorted index 0)
    if (motorStepPulsePrimary[0] != 0)
      digitalWrite(motorStepPulsePrimary[0], HIGH);
    if (motorStepPulseSecondary[0] != 0)
      digitalWrite(motorStepPulseSecondary[0], HIGH);
    pulseCountMax++;

    // Slot 1 - Medium1 (sorted index 1)
    if (StepperMotor_Joint_Pulses[1] > 0)
    {
      current_pos_medium1 = (ratio_medium1 != 0.0f) ? (i / ratio_medium1) : 0.0f;
      if (current_pos_medium1 - step_counter_medium1 >= 1.0f)
      {
        if (motorStepPulsePrimary[1] != 0)
          digitalWrite(motorStepPulsePrimary[1], HIGH);
        if (motorStepPulseSecondary[1] != 0)
          digitalWrite(motorStepPulseSecondary[1], HIGH);
        step_counter_medium1++;
        pulseCountMedium1++;
      }
    }

    // Slot 2 - Medium2 (sorted index 2)
    if (StepperMotor_Joint_Pulses[2] > 0)
    {
      current_pos_medium2 = (ratio_medium2 != 0.0f) ? (i / ratio_medium2) : 0.0f;
      if (current_pos_medium2 - step_counter_medium2 >= 1.0f)
      {
        if (motorStepPulsePrimary[2] != 0)
          digitalWrite(motorStepPulsePrimary[2], HIGH);
        if (motorStepPulseSecondary[2] != 0)
          digitalWrite(motorStepPulseSecondary[2], HIGH);
        step_counter_medium2++;
        pulseCountMedium2++;
      }
    }

    // Slot 3 - Min (sorted index 3)
    if (StepperMotor_Joint_Pulses[3] > 0)
    {
      current_pos_min = (ratio_min != 0.0f) ? (i / ratio_min) : 0.0f;
      if (current_pos_min - step_counter_min >= 1.0f)
      {
        if (motorStepPulsePrimary[3] != 0)
          digitalWrite(motorStepPulsePrimary[3], HIGH);
        // no secondary for D
        step_counter_min++;
        pulseCountMin++;
      }
    }

    // ── Delay HIGH ─────────────────────────────────────────────────────────────
    unsigned long rampedDelay = getRampedDelay(i, maxPulses, delay_pulse_step);
    delayMicroseconds(rampedDelay);

    // ── LOW phase ──────────────────────────────────────────────────────────────

    // Slot 0
    if (motorStepPulsePrimary[0] != 0)
      digitalWrite(motorStepPulsePrimary[0], LOW);
    if (motorStepPulseSecondary[0] != 0)
      digitalWrite(motorStepPulseSecondary[0], LOW);

    // Slot 1
    if (StepperMotor_Joint_Pulses[1] > 0)
    {
      if (motorStepPulsePrimary[1] != 0)
        digitalWrite(motorStepPulsePrimary[1], LOW);
      if (motorStepPulseSecondary[1] != 0)
        digitalWrite(motorStepPulseSecondary[1], LOW);
    }

    // Slot 2
    if (StepperMotor_Joint_Pulses[2] > 0)
    {
      if (motorStepPulsePrimary[2] != 0)
        digitalWrite(motorStepPulsePrimary[2], LOW);
      if (motorStepPulseSecondary[2] != 0)
        digitalWrite(motorStepPulseSecondary[2], LOW);
    }

    // Slot 3 (Joint D)
    if (StepperMotor_Joint_Pulses[3] > 0)
    {
      if (motorStepPulsePrimary[3] != 0)
        digitalWrite(motorStepPulsePrimary[3], LOW);
    }

    // ── Delay LOW ──────────────────────────────────────────────────────────────
    delayMicroseconds(rampedDelay);
  }

  Serial.println("DONE_MOTOR_MOVING_ACTION");
}

// ─────────────────────────────────────────────────────────────────────────────
// Command parsing
// Command parsing function to handle Python's pulse-sorted format
// Python sends: "M98-B67+A38-C120-D" (motors sorted by pulse count, not letter)
void Parse_Command()
{
  // String inChar = Serial.readString();
  String inChar = Serial.readStringUntil('\n'); // more better: read until newline
  inChar.trim();                                // Remove extra whitespace

  if (inChar.length() == 0)
  {
    return; // nothing to parse
  }

  delayMicroseconds(1);

  Capturefirstinchar = inChar[0];

  // Initialize - Reset arrays (4 sorted slots)
  for (int i = 0; i < 4; i++)
  {
    StepperMotor_Joint_Pulses[i] = 0;
    motorStepPulsePrimary[i] = 0;
    motorStepPulseSecondary[i] = 0;
    StepperMotorJointLetters[i] = 0;
  }

  // Reset individual joint pulses
  StepperMotorPulse_Joint_A = 0;
  StepperMotorPulse_Joint_B = 0;
  StepperMotorPulse_Joint_C = 0;
  StepperMotorPulse_Joint_D = 0;

  // Parser state
  bool isNegative = false;
  int sortedIndex = 0; // Track position in command: 0=Max, 1=Medium1, 2=Medium2, 3=Min

  // ── PING ───────────────────────────────────────────────────────────────────
  if (inChar[0] == 'P')
  {
    Serial.println("PONG");
    numberBufferString = "";
    return; // Done, no further parsing needed
  }

  // ── START ──────────────────────────────────────────────────────────────────
  if ((inChar[0] == 'S') && (Start_mode == 0))
  {
    // Enable all 5 stepper drivers
    digitalWrite(Enable1, LOW);
    digitalWrite(Enable2, LOW);
    digitalWrite(Enable3, LOW);
    digitalWrite(Enable4, LOW);
    digitalWrite(Enable5, LOW);

    // Set initial directions for home move
    digitalWrite(DirectionMotor1, HIGH);
    digitalWrite(DirectionMotor2, HIGH);
    digitalWrite(DirectionMotor3, LOW);
    digitalWrite(DirectionMotor4, HIGH);
    digitalWrite(DirectionMotor5, LOW);

    // // ── Initial Position Calibration ──────────────────────────────────────
    // // Joint B - Optical Sensor B - Motor 2 & 3
    // for (int x = 0; x < 10000; x++)
    // {
    //   OpticalSensor_Joint_B = digitalRead(Sensor_Stop_Joint_B);
    //   if (OpticalSensor_Joint_B == 1)
    //     break;
    //   digitalWrite(StepPulseMotor2, HIGH);
    //   digitalWrite(StepPulseMotor3, HIGH);
    //   delayMicroseconds(delay_pulse_step);
    //   digitalWrite(StepPulseMotor2, LOW);
    //   digitalWrite(StepPulseMotor3, LOW);
    //   delayMicroseconds(delay_pulse_step);
    // }

    // // Joint A - Optical Sensor A - Motor 1
    // for (int x = 0; x < 10000; x++)
    // {
    //   OpticalSensor_Joint_A = digitalRead(Sensor_Stop_Joint_A);
    //   if (OpticalSensor_Joint_A == 1)
    //     break;
    //   digitalWrite(StepPulseMotor1, HIGH);
    //   delayMicroseconds(delay_pulse_step);
    //   digitalWrite(StepPulseMotor1, LOW);
    //   delayMicroseconds(delay_pulse_step);
    // }

    // // Joint C - Optical Sensor C - Motor 4
    // for (int x = 0; x < 10000; x++)
    // {
    //   OpticalSensor_Joint_C = digitalRead(Sensor_Stop_Joint_C);
    //   if (OpticalSensor_Joint_C == 1)
    //     break;
    //   digitalWrite(StepPulseMotor4, HIGH);
    //   delayMicroseconds(delay_pulse_step);
    //   digitalWrite(StepPulseMotor4, LOW);
    //   delayMicroseconds(delay_pulse_step);
    // }

    // // Joint D - Optical Sensor D - Motor 5
    // for (int x = 0; x < 10000; x++)
    // {
    //   OpticalSensor_Joint_D = digitalRead(Sensor_Stop_Joint_D);
    //   if (OpticalSensor_Joint_D == 1)
    //     break;
    //   digitalWrite(StepPulseMotor5, HIGH);
    //   delayMicroseconds(delay_pulse_step);
    //   digitalWrite(StepPulseMotor5, LOW);
    //   delayMicroseconds(delay_pulse_step);
    // }

    // ── Move to HOME position ───────────────────────────────────────────────

    // Joint A - Motor 1
    // for (int x = 0; x < 500; x++)
    // {
    //   digitalWrite(StepPulseMotor1, HIGH);
    //   delayMicroseconds(delay_pulse_step);
    //   digitalWrite(StepPulseMotor1, LOW);
    //   delayMicroseconds(delay_pulse_step);
    // }

    // Joint D - Motor 5 (Wrist stepper)
    for (int x = 0; x < 5130; x++)
    {
      digitalWrite(StepPulseMotor5, HIGH);
      delayMicroseconds(delay_pulse_step);
      digitalWrite(StepPulseMotor5, LOW);
      delayMicroseconds(delay_pulse_step);
    }

    // Joint C - Motor 4
    for (int x = 0; x < 2600; x++)
    {
      digitalWrite(StepPulseMotor4, HIGH);
      delayMicroseconds(delay_pulse_step);
      digitalWrite(StepPulseMotor4, LOW);
      delayMicroseconds(delay_pulse_step);
    }

    // Joint B - Motor 2 & 3
    for (int x = 0; x < 2600; x++)
    {
      digitalWrite(StepPulseMotor2, HIGH);
      digitalWrite(StepPulseMotor3, HIGH);
      delayMicroseconds(delay_pulse_step);
      digitalWrite(StepPulseMotor2, LOW);
      digitalWrite(StepPulseMotor3, LOW);
      delayMicroseconds(delay_pulse_step);
    }

    // Joint C - Motor 4
    for (int x = 0; x < 2800; x++)
    {
      digitalWrite(StepPulseMotor4, HIGH);
      delayMicroseconds(delay_pulse_step);
      digitalWrite(StepPulseMotor4, LOW);
      delayMicroseconds(delay_pulse_step);
    }

    // Joint B - Motor 2 & 3
    for (int x = 0; x < 1500; x++)
    {
      digitalWrite(StepPulseMotor2, HIGH);
      digitalWrite(StepPulseMotor3, HIGH);
      delayMicroseconds(delay_pulse_step);
      digitalWrite(StepPulseMotor2, LOW);
      digitalWrite(StepPulseMotor3, LOW);
      delayMicroseconds(delay_pulse_step);
    }

    // Serial.println("Robot mode: ON");
    Serial.println("DONE_START_ACTION");
    Start_mode = 1;
    Stop_mode = 0;
    Gripper_mode = 1;                      // Gripper state: 0=Open, 1=Closed
    GripperServo.write(GRIPPER_MAX_ANGLE); // Open gripper at start
    numberBufferString = "";
  }

  // ── START (already started) ────────────────────────────────────────────────
  else if ((inChar[0] == 'S') && (Start_mode == 1))
  {
    Serial.println("ARM_ALREADY_STARTED");
    numberBufferString = "";
  }

  // ── STOP ───────────────────────────────────────────────────────────────────
  else if ((inChar[0] == 'T') && (Stop_mode == 0))
  {
    // Disable all 5 stepper drivers
    digitalWrite(Enable1, HIGH);
    digitalWrite(Enable2, HIGH);
    digitalWrite(Enable3, HIGH);
    digitalWrite(Enable4, HIGH);
    digitalWrite(Enable5, HIGH);

    // Pull step pins LOW
    digitalWrite(StepPulseMotor1, LOW);
    digitalWrite(StepPulseMotor2, LOW);
    digitalWrite(StepPulseMotor3, LOW);
    digitalWrite(StepPulseMotor4, LOW);
    digitalWrite(StepPulseMotor5, LOW);

    // Serial.println("Robot mode: OFF");
    Serial.println("DONE_STOP_ACTION");
    Start_mode = 0;
    Stop_mode = 1;
    Gripper_mode = 0;                      // Reset gripper state to open - 0=Open, 1=Closed
    GripperServo.write(GRIPPER_MIN_ANGLE); // Close gripper at stop
    numberBufferString = "";
  }

  // ── STOP (already stopped) ─────────────────────────────────────────────────
  else if ((inChar[0] == 'T') && (Stop_mode == 1))
  {
    Serial.println("ARM_ALREADY_STOPPED");
    numberBufferString = "";
  }

  // ── GRIPPER ON (Grip) ──────────────────────────────────────────────────────
  else if ((inChar[0] == 'G') && (Start_mode == 1))
  {
    if (Gripper_mode == 0)
    {
      // Move from GRIPPER_MAX_ANGLE = 100 to GRIPPER_MIN_ANGLE = 0 degrees
      for (int ServoAngle = GRIPPER_MIN_ANGLE; ServoAngle <= GRIPPER_MAX_ANGLE; ServoAngle += GRIPPER_STEP)
      {
        GripperServo.write(ServoAngle); // Set servo position
        delay(GRIPPER_STEP_DELAY);      // Wait for the servo to reach the position
      }

      // Serial.println("Robot Arm Starts Gripper");
      Serial.println("DONE_GRIPPED_ACTION");
      numberBufferString = "";
      Gripper_mode = 1;
    }
    else
    {
      Serial.println("GRIPPER_ALREADY_CLOSED");
    }
  }

  // ── GRIPPER OFF (Release) ──────────────────────────────────────────────────
  else if ((inChar[0] == 'R') && (Start_mode == 1))
  {
    if (Gripper_mode == 1)
    {
      // Move from GRIPPER_MIN_ANGLE = 0 back to GRIPPER_MAX_ANGLE = 100 degrees
      for (int ServoAngle = GRIPPER_MAX_ANGLE; ServoAngle >= GRIPPER_MIN_ANGLE; ServoAngle -= GRIPPER_STEP)
      {
        GripperServo.write(ServoAngle);
        delay(GRIPPER_STEP_DELAY);
      }

      // Serial.println("Robot Arm Releases Gripper");
      Serial.println("DONE_RELEASED_ACTION");
      numberBufferString = "";
      Gripper_mode = 0;
    }
    else
    {
      Serial.println("GRIPPER_ALREADY_OPEN");
    }
  }

  // ── MOTOR MOVE: Parse command format: M98-B67+A38-C120D ──────────────────
  // Python sends motors sorted by pulse count (max to min)
  else if ((inChar[0] == 'M') && (Start_mode == 1))
  {
    // parse characters after the initial 'M'
    for (int x = 1; x < inChar.length(); x++)
    {
      char currentChar = inChar[x];

      if (currentChar == '-')
      {
        isNegative = true;
      }
      else if (currentChar == '+')
      {
        isNegative = false;
      }
      else if (isDigit(currentChar))
      {
        numberBufferString += currentChar;
      }
      else if (currentChar == 'A' || currentChar == 'B' || currentChar == 'C' || currentChar == 'D')
      {
        long pulseCount = numberBufferString.toInt();

        // Store in sorted arrays based on position in command
        if (sortedIndex < 4)
        {
          StepperMotor_Joint_Pulses[sortedIndex] = pulseCount;
          StepperMotorJointLetters[sortedIndex] = currentChar;

          // Set direction and assign step pin based on motor letter
          switch (currentChar)
          {
          case 'A':
            StepperMotorPulse_Joint_A = pulseCount;
            motorStepPulsePrimary[sortedIndex] = StepPulseMotor1;
            motorStepPulseSecondary[sortedIndex] = 0;
            // direction for motor1 according to sign
            digitalWrite(DirectionMotor1, isNegative ? HIGH : LOW);
            break;

          case 'B':
            StepperMotorPulse_Joint_B = pulseCount;
            // B maps to two physical motors: StepPulseMotor2 and StepPulseMotor3
            motorStepPulsePrimary[sortedIndex] = StepPulseMotor2;
            motorStepPulseSecondary[sortedIndex] = StepPulseMotor3;
            // set directions: Motor2 follows sign; Motor3 opposite
            digitalWrite(DirectionMotor2, isNegative ? HIGH : LOW);
            digitalWrite(DirectionMotor3, isNegative ? LOW : HIGH);
            break;
          case 'C':
            StepperMotorPulse_Joint_C = pulseCount;
            motorStepPulsePrimary[sortedIndex] = StepPulseMotor4;
            motorStepPulseSecondary[sortedIndex] = 0;
            // direction for motor4 according to sign
            digitalWrite(DirectionMotor4, isNegative ? HIGH : LOW);
            break;
          case 'D':
            StepperMotorPulse_Joint_D = pulseCount;
            motorStepPulsePrimary[sortedIndex] = StepPulseMotor5;
            motorStepPulseSecondary[sortedIndex] = 0;
            // direction for motor5 according to sign
            digitalWrite(DirectionMotor5, isNegative ? HIGH : LOW);
            break;
          }

          sortedIndex++;
        }

        numberBufferString = "";
        isNegative = false;
      }
      else
      {
        // ignore unknown chars (\r, spaces, etc.)
      }
    }
    // Always use sorted movement for both FK and IK
    Handle_Motors_Sorted();
    return;
  }
  // Start Calibration First
  else
  {
    // if not recognized command
    Serial.println("PLEASE_START_CALIBRATING_THE_ARM_FIRST");
  }
}