#ifndef SAFETY_MODES_HONDA_H
#define SAFETY_MODES_HONDA_H

#include "opendbc/safety/declarations.h"

// All common address checks except SCM_BUTTONS which isn't on one Nidec safety configuration
#define HONDA_COMMON_NO_SCM_FEEDBACK_RX_CHECKS(pt_bus)                                                                                      \
  {.msg = {{0x1A6, (pt_bus), 8, 25U, .max_counter = 3U, .ignore_quality_flag = true},                  /* SCM_BUTTONS */       \
           {0x296, (pt_bus), 4, 25U, .max_counter = 3U, .ignore_quality_flag = true}, { 0 }}},                                 \
  {.msg = {{0x158, (pt_bus), 8, 100U, .max_counter = 3U, .ignore_quality_flag = true}, { 0 }, { 0 }}},  /* ENGINE_DATA */      \
  {.msg = {{0x17C, (pt_bus), 8, 100U, .max_counter = 3U, .ignore_quality_flag = true}, { 0 }, { 0 }}},  /* POWERTRAIN_DATA */  \

#define HONDA_COMMON_RX_CHECKS(pt_bus)                                                                                                  \
  HONDA_COMMON_NO_SCM_FEEDBACK_RX_CHECKS(pt_bus)                                                                                        \
  {.msg = {{0x326, (pt_bus), 8, 10U, .max_counter = 3U, .ignore_quality_flag = true}, { 0 }, { 0 }}},  /* SCM_FEEDBACK */  \

// Alternate brake message is used on some Honda Bosch, and Honda Bosch radarless (where PT bus is 0)
#define HONDA_ALT_BRAKE_ADDR_CHECK(pt_bus)                                                                                              \
  {.msg = {{0x1BE, (pt_bus), 3, 50U, .max_counter = 3U, .ignore_quality_flag = true}, { 0 }, { 0 }}},  /* BRAKE_MODULE */  \

// Accord on the angle-loop EPS firmware: the measured angle and the wheel speeds the angle setpoint check uses
#define HONDA_ANGLE_LOOP_RX_CHECKS(pt_bus)                                                                                              \
  {.msg = {{0x14A, (pt_bus), 8, 100U, .max_counter = 3U, .ignore_quality_flag = true}, { 0 }, { 0 }}},  /* STEERING_SENSORS */  \
  {.msg = {{0x1D0, (pt_bus), 8, 50U, .ignore_counter = true, .ignore_quality_flag = true}, { 0 }, { 0 }}},  /* WHEEL_SPEEDS */  \

#define HONDA_GAS_INTERCEPTOR_ADDR_CHECK \
  {.msg = {{0x201, 0, 6, 50U, .max_counter = 15U, .ignore_checksum = true, .ignore_counter = true, .ignore_quality_flag = true}, { 0 }, { 0 }}}, \

#define HONDA_N_COMMON_TX_MSGS \
  {0xE4,  0, 5, .check_relay = true},   \
  {0x194, 0, 4, .check_relay = true},   \
  {0x1FA, 0, 8, .check_relay = false},  \
  {0x30C, 0, 8, .check_relay = true},   \
  {0x33D, 0, 5, .check_relay = true},   \

#define HONDA_BTN_MAIN 1U
#define HONDA_BTN_CANCEL 2U
#define HONDA_BTN_SET 3U
#define HONDA_BTN_RESUME 4U

static unsigned int honda_get_pt_bus(void) {
  return ((safety_setup.honda_hw == HONDA_BOSCH) && !safety_setup.honda_bosch_radarless && !safety_setup.honda_bosch_canfd) ? 1U : 0U;
}

static uint32_t honda_get_checksum(const CANPacket_t *msg) {
  uint32_t checksum_byte = GET_LEN(msg) - 1U;
  return (uint32_t)msg->data[checksum_byte] & 0xFU;
}

static uint32_t honda_compute_checksum(const CANPacket_t *msg) {
  int len = (int)GET_LEN(msg);
  uint8_t checksum = 0U;
  unsigned int addr = msg->addr;
  while (addr > 0U) {
    checksum += (uint8_t)(addr & 0xFU); addr >>= 4;
  }
  for (int j = 0; j < len; j++) {
    uint8_t byte = msg->data[j];
    checksum += (uint8_t)(byte & 0xFU) + (byte >> 4U);
    if (j == (len - 1)) {
      checksum -= (byte & 0xFU);  // remove checksum in message
    }
  }
  return (uint8_t)((8U - checksum) & 0xFU);
}

static uint8_t honda_get_counter(const CANPacket_t *msg) {
  uint32_t counter_byte = GET_LEN(msg) - 1U;
  return (msg->data[counter_byte] >> 4U) & 0x3U;
}

static int HONDA_GET_INTERCEPTOR(const CANPacket_t *msg) {
  uint16_t val1 = (uint16_t)((uint16_t)msg->data[0] << 8U) | (uint16_t)msg->data[1];
  uint16_t val2 = (uint16_t)((uint16_t)msg->data[2] << 8U) | (uint16_t)msg->data[3];
  uint16_t avg  = (uint16_t)((val1 + val2) / 2U);

  return (int)avg;
}

// restart the angle limiter range at the wheel: the last 6 STEERING_SENSORS samples, within openpilot's setpoint limit
static void honda_angle_limiter_restart(void) {
  const int max_angle = 4000;  // 400 deg, as HONDA_ANGLE_LOOP_LIMITS.max_angle
  safety.honda_angle_limiter_min = safety_clamp_int(safety.angle_meas.min, -max_angle, max_angle);
  safety.honda_angle_limiter_max = safety_clamp_int(safety.angle_meas.max, -max_angle, max_angle);
}

static void honda_rx_hook(const CANPacket_t *msg) {
  const bool pcm_cruise = ((safety_setup.honda_hw == HONDA_BOSCH) && !safety_setup.honda_bosch_long) || ((safety_setup.honda_hw == HONDA_NIDEC) && !safety_setup.enable_gas_interceptor);
  unsigned int pt_bus = honda_get_pt_bus();

  // sample speed
  if (msg->addr == 0x158U) {
    safety.vehicle_moving = (msg->data[0] | msg->data[1]) != 0U;
  }

  // check ACC main state
  // 0x326 for all Bosch and some Nidec, 0x1A6 for some Nidec
  if ((msg->addr == 0x326U) || (msg->addr == 0x1A6U)) {
    safety.acc_main_on = GET_BIT(msg, ((msg->addr == 0x326U) ? 28U : 47U));
    if (!safety.acc_main_on) {
      exit_controls();
    }
  }

  // enter controls when PCM enters cruise state
  if (pcm_cruise && (msg->addr == 0x17CU)) {
    const bool cruise_engaged = GET_BIT(msg, 38U);
    // engage on rising edge
    if (cruise_engaged && !safety.cruise_engaged_prev) {
      enter_controls();
    }

    // Since some Nidec cars can brake down to 0 after the PCM disengages,
    // we don't disengage when the PCM does.
    if (!cruise_engaged && (safety_setup.honda_hw != HONDA_NIDEC)) {
      exit_controls();
    }
    safety.cruise_engaged_prev = cruise_engaged;
  }

  // state machine to enter and exit controls for button enabling
  // 0x1A6 for the ILX, 0x296 for the Civic Touring
  if (msg_matches(msg, 0x1A6U, pt_bus) || msg_matches(msg, 0x296U, pt_bus)) {
    uint8_t button = (msg->data[0] & 0xE0U) >> 5;

    int cruise_setting = (msg->data[(msg->addr == 0x296U) ? 0U : 5U] & 0x0CU) >> 2U;
    if (cruise_setting == 1) {
      safety.mads_button_press = MADS_BUTTON_PRESSED;
    } else if (cruise_setting == 0) {
      safety.mads_button_press = MADS_BUTTON_NOT_PRESSED;
    } else {
    }

    // enter controls on the falling edge of set or resume
    bool set = (button != HONDA_BTN_SET) && (safety.cruise_button_prev == HONDA_BTN_SET);
    bool res = (button != HONDA_BTN_RESUME) && (safety.cruise_button_prev == HONDA_BTN_RESUME);
    if (safety.acc_main_on && !pcm_cruise && (set || res)) {
      enter_controls();
    }

    // exit controls once main or cancel are pressed
    if ((button == HONDA_BTN_MAIN) || (button == HONDA_BTN_CANCEL)) {
      exit_controls();
    }
    safety.cruise_button_prev = button;
  }

  // user brake signal on 0x17C reports applied brake from computer brake on accord
  // and crv, which prevents the usual brake safety from working correctly. these
  // cars have a signal on 0x1BE which only detects user's brake being applied so
  // in these cases, this is used instead.
  // most hondas: 0x17C
  // accord, crv: 0x1BE
  if (safety_setup.honda_alt_brake_msg) {
    if (msg->addr == 0x1BEU) {
      safety.brake_pressed = GET_BIT(msg, 4U);
    }
  } else {
    if (msg->addr == 0x17CU) {
      // also if brake switch is 1 for two CAN frames, as brake pressed is delayed
      const bool brake_switch = GET_BIT(msg, 32U);
      safety.brake_pressed = (GET_BIT(msg, 53U)) || (brake_switch && safety.honda_brake_switch_prev);
      safety.honda_brake_switch_prev = brake_switch;
    }
  }

  // length check because bosch hardware also uses this id (0x201 w/ len = 8)
  if (msg->addr == 0x201U) {
    // panda interceptor threshold needs to be equivalent to openpilot threshold to avoid controls mismatches
    // If thresholds are mismatched then it is possible for panda to see the gas fall and rise while openpilot is in the pre-enabled state
    // Threshold calculated from DBC gains: round(((83.3 / 0.253984064) + (83.3 / 0.126992032)) / 2) = 492
    const int honda_gas_interceptor_thrsld = 492;
    int gas_interceptor = HONDA_GET_INTERCEPTOR(msg);
    safety.gas_pressed = gas_interceptor > honda_gas_interceptor_thrsld;
    safety.gas_interceptor_prev = gas_interceptor;
  }

  if (!safety_setup.enable_gas_interceptor) {
    if (msg->addr == 0x17CU) {
      safety.gas_pressed = msg->data[0] != 0U;
    }
  }

  // Accord angle-loop EPS: inputs of the angle setpoint check, all on the powertrain bus
  if (safety_setup.honda_angle_loop) {
    // STEERING_SENSORS: STEER_ANGLE in -0.1 deg, the scale and sign of the 0xE4 setpoint
    if (msg_matches(msg, 0x14AU, pt_bus)) {
      update_sample(&safety.angle_meas, to_signed(GET_BYTES_BE(msg, 0, 2), 16));
      // the angle is a valid absolute angle only while all three STEER_SENSOR_STATUS bits are 1. Count the valid
      // samples in a row, so that no sample from an invalid state is left in the angle window when steering resumes
      if ((msg->data[4] & 0x7U) == 0x7U) {
        safety.honda_angle_valid_samples += 1;
        // the window has just become fully valid: restart the limiter range at it. A restart while steering was not
        // allowed may have used samples from the invalid state
        if (safety.honda_angle_valid_samples == MAX_SAMPLE_VALS) {
          honda_angle_limiter_restart();
        }
        safety.honda_angle_valid_samples = safety_min_int(safety.honda_angle_valid_samples, MAX_SAMPLE_VALS + 1);
      } else {
        safety.honda_angle_valid_samples = 0;
      }
    }

    // WHEEL_SPEEDS: the average of the four wheels, as openpilot's vEgoRaw above 6 m/s
    if (msg_matches(msg, 0x1D0U, pt_bus)) {
      uint32_t fl = ((uint32_t)msg->data[0] << 7) | ((uint32_t)msg->data[1] >> 1);
      uint32_t fr = (((uint32_t)msg->data[1] & 0x1U) << 14) | ((uint32_t)msg->data[2] << 6) | ((uint32_t)msg->data[3] >> 2);
      uint32_t rl = (((uint32_t)msg->data[3] & 0x3U) << 13) | ((uint32_t)msg->data[4] << 5) | ((uint32_t)msg->data[5] >> 3);
      uint32_t rr = (((uint32_t)msg->data[5] & 0x7U) << 12) | ((uint32_t)msg->data[6] << 4) | ((uint32_t)msg->data[7] >> 4);
      UPDATE_VEHICLE_SPEED((float)(fl + fr + rl + rr) / 4.0f * 0.01f * KPH_TO_MS);
    }

    // ENGINE_DATA: XMISSION_SPEED as the second speed source. On this car it reads 2.6-3.2 % below the wheel-speed
    // average (median ratio 1.027 over the drive logs), so it is compared scaled by 1.028: the largest difference over
    // those logs is then 0.41 m/s above 5 m/s (1.08 m/s unscaled) and 0.79 m/s near standstill
    if (msg_matches(msg, 0x158U, pt_bus)) {
      speed_mismatch_check((float)GET_BYTES_BE(msg, 0, 2) * 0.01f * KPH_TO_MS * 1.028f);
    }
  }

  if (msg_matches(msg, 0x1FAU, 2U)) {
    bool honda_stock_aeb = GET_BIT(msg, 29U);
    uint32_t honda_stock_brake = GET_BYTES_BE(msg, 0, 2) >> 6;

    if (safety_setup.honda_nidec_hybrid) {
      honda_stock_brake = (msg->data[6] << 2) | (msg->data[7] >> 6);
    }

    safety.honda_fwd_brake = honda_stock_aeb && (safety.honda_fwd_brake || (honda_stock_brake >= safety.honda_brake));
  }
}

// Accord on the angle-loop ("6x") EPS firmware. The EPS closes its own angle loop on the 0xE4 setpoint and applies no
// rate limit or plausibility check of its own. openpilot sends the setpoint of the vehicle model limiter (lateral
// accel and jerk, as Tesla), but it clips what it SENDS to the measured angle +/- an error band, and it does not feed
// the clipped value back into the limiter (carcontroller.py _update_angle). The panda cannot see that limiter, so it
// keeps [honda_angle_limiter_min, honda_angle_limiter_max], the range of every limiter setpoint that is consistent
// with the frames so far. A steering frame passes if
//  - it is a limiter setpoint: within one jerk step of that range and inside the lateral accel limit, or
//  - it is a limiter setpoint pulled towards the wheel by the error clip: at least the smallest error band away
//    from a recent measured angle, on the side away from the wheel. The limiter setpoint then lies beyond it.
// So every setpoint that passes lies between a setpoint the Tesla rule accepts and the wheel.
// A blocked steering request never reaches the EPS (the radar repeats the last accepted frame to the EPS) and says
// nothing about openpilot's limiter, which runs on: the range then carries the prediction for a few frames, and
// restarts at the wheel after that and on every idle frame.
static bool honda_angle_loop_steer_check(const CANPacket_t *msg) {
  const AngleSteeringLimits HONDA_ANGLE_LOOP_LIMITS = {
    .max_angle = 4000,  // 400 deg, openpilot's setpoint limit (the EPS clamps its setpoint at +-4096)
    .angle_deg_to_can = 10.0f,
    .frequency = 100U,
  };

  // NOTE: HONDA_ACCORD on the angle-loop EPS, to match openpilot
  const AngleSteeringParams HONDA_ANGLE_LOOP_PARAMS = {
    .slip_factor = -0.0006999872680281922f,  // calc_slip_factor(VM)
    .steer_ratio = 16.84f,
    .wheelbase = 2.83f,
  };

  // smallest error band openpilot clips the sent setpoint to (ANGLE_ERROR_MAX_V), 12.2 deg
  const int HONDA_ANGLE_LOOP_MIN_ERROR = 122;
  const uint8_t HONDA_ANGLE_LOOP_ARM = 2U;  // STEER_CONTROL_ARM: the EPS angle loop runs only while it reads 2
  // openpilot's MAX_ANGLE_RATE, 2.5 deg per frame, + 1 count: the step limit where the jerk limit is looser (low speed)
  const int HONDA_ANGLE_LOOP_MAX_DELTA = 26;
  // blocked steering requests in a row over which the range carries the prediction, before it restarts at the wheel
  const int HONDA_ANGLE_LOOP_MAX_CARRY = 4;

  // as steer_angle_cmd_checks_vm
  const float MAX_LATERAL_ACCEL = ISO_LATERAL_ACCEL + (EARTH_G * AVERAGE_ROAD_ROLL);  // ~3.6 m/s^2
  const float MAX_LATERAL_JERK = 3.0f + (EARTH_G * AVERAGE_ROAD_ROLL);  // ~3.6 m/s^3

  // STEER_TORQUE carries the setpoint in -0.1 deg, STEER_TORQUE_REQUEST is byte 2 bit 7, STEER_CONTROL_ARM bits 3:2
  const int desired_angle = to_signed(GET_BYTES_BE(msg, 0, 2), 16);
  const bool steer_req = GET_BIT(msg, 23U);
  const uint8_t arm = (msg->data[2] >> 2) & 0x3U;

  // only controls_allowed, not controls_allowed_lateral: the check is designed for steering inside a cruise engagement.
  // the measured angle must be valid over the whole angle window: the EPS servoes from it and every limit below is
  // relative to it
  const bool steer_allowed = safety.controls_allowed && (safety.honda_angle_valid_samples >= MAX_SAMPLE_VALS) && !safety.safety_rx_checks_invalid;

  bool limit_violation = false;
  int predicted_min = safety.honda_angle_limiter_min;
  int predicted_max = safety.honda_angle_limiter_max;

  if (steer_req) {
    // fudge the speed by 1 m/s each way, so that openpilot's speed lies between the two
    const float speed_lower = safety_max_float(vehicle_speed_ms(safety.vehicle_speed.min) - 1.0f, 1.0f);
    const float speed_upper = safety_max_float(vehicle_speed_ms(safety.vehicle_speed.max) + 1.0f, 1.0f);
    const float curvature_factor_lower = get_curvature_factor(speed_lower, HONDA_ANGLE_LOOP_PARAMS);
    const float curvature_factor_upper = get_curvature_factor(speed_upper, HONDA_ANGLE_LOOP_PARAMS);

    // *** ISO lateral jerk limit, as steer_angle_cmd_checks_vm ***
    const float max_curvature_rate_sec = MAX_LATERAL_JERK / (speed_lower * speed_lower);
    const float max_angle_rate_sec = get_angle_from_curvature(max_curvature_rate_sec, curvature_factor_lower, HONDA_ANGLE_LOOP_PARAMS);
    const float max_angle_delta = max_angle_rate_sec / (float)HONDA_ANGLE_LOOP_LIMITS.frequency;
    const int max_angle_delta_can = safety_min_int(limit_to_can(max_angle_delta, HONDA_ANGLE_LOOP_LIMITS.angle_deg_to_can, 1.0f), HONDA_ANGLE_LOOP_MAX_DELTA);

    // *** ISO lateral accel limit: the highest limit openpilot can use as steer_angle_cmd_checks_vm, and the lowest ***
    const float max_angle_upper = get_angle_from_curvature(MAX_LATERAL_ACCEL / (speed_lower * speed_lower), curvature_factor_lower, HONDA_ANGLE_LOOP_PARAMS);
    const float max_angle_lower = get_angle_from_curvature(MAX_LATERAL_ACCEL / (speed_upper * speed_upper), curvature_factor_upper, HONDA_ANGLE_LOOP_PARAMS);
    const int max_angle_upper_can = safety_min_int(limit_to_can(max_angle_upper, HONDA_ANGLE_LOOP_LIMITS.angle_deg_to_can, 1.0f), HONDA_ANGLE_LOOP_LIMITS.max_angle);
    const int max_angle_lower_can = safety_clamp_int(limit_to_can(max_angle_lower, HONDA_ANGLE_LOOP_LIMITS.angle_deg_to_can, -1.0f), 0, max_angle_upper_can);

    // the limiter setpoint of this frame: one jerk step beyond last frame's range, then clipped to the accel limit as
    // openpilot clips it. The clip can step a setpoint that is beyond the limit down to the limit, as on activation
    // while cornering above the limit
    const int stepped_min = safety.honda_angle_limiter_min - max_angle_delta_can;
    const int stepped_max = safety.honda_angle_limiter_max + max_angle_delta_can;
    predicted_min = (stepped_min >= 0) ? safety_min_int(stepped_min, max_angle_lower_can) : safety_max_int(stepped_min, -max_angle_upper_can);
    predicted_max = (stepped_max <= 0) ? safety_max_int(stepped_max, -max_angle_lower_can) : safety_min_int(stepped_max, max_angle_upper_can);

    if (steer_allowed) {
      // the error clip pulls the sent setpoint towards the wheel, so a setpoint that is at least the smallest error band
      // below (above) a recent measured angle may come from a limiter setpoint at or below (above) it
      const bool limiter_at_or_below = desired_angle <= (safety.angle_meas.max - HONDA_ANGLE_LOOP_MIN_ERROR + 1);
      const bool limiter_at_or_above = desired_angle >= (safety.angle_meas.min + HONDA_ANGLE_LOOP_MIN_ERROR - 1);
      const int new_limiter_min = limiter_at_or_below ? predicted_min : safety_max_int(predicted_min, desired_angle);
      const int new_limiter_max = limiter_at_or_above ? predicted_max : safety_min_int(predicted_max, desired_angle);

      const bool range_violation = new_limiter_min > new_limiter_max;
      if (!range_violation) {
        safety.honda_angle_limiter_min = new_limiter_min;
        safety.honda_angle_limiter_max = new_limiter_max;
      }

      // *** angle real time rate limit check ***
      // start a new window first if the last one has expired: rt_angle_rate_limit_check compares the count before it
      // restarts the window, so after a burst the first request of any later window (as when steering resumes after
      // an idle period) would be blocked by the old count
      if (safety_get_ts_elapsed(safety_ts, safety.ts_angle_check_last) >= MAX_RT_INTERVAL) {
        safety.rt_angle_msgs = 0U;
        safety.ts_angle_check_last = safety_ts;
      }
      const bool rt_violation = rt_angle_rate_limit_check(HONDA_ANGLE_LOOP_LIMITS);

      // the EPS angle loop must be armed whenever a setpoint is requested
      const bool arm_violation = arm != HONDA_ANGLE_LOOP_ARM;
      limit_violation = range_violation || rt_violation || arm_violation;
    }
  }

  // not steering: the field carries no setpoint (not the measured angle, as on Tesla)
  const bool inactive_angle_violation = !steer_req && (desired_angle != 0);

  // no steering request while lateral control is not allowed
  const bool controls_violation = !steer_allowed && steer_req;
  const bool violation = limit_violation || inactive_angle_violation || controls_violation;

  // a blocked steering request: carry the predicted range, as openpilot's limiter runs on, for up to
  // HONDA_ANGLE_LOOP_MAX_CARRY requests in a row. This does not widen the envelope: the range grows by one jerk step per
  // frame whether the frame passes or not
  if (steer_req && violation) {
    safety.honda_angle_blocked_frames = safety_min_int(safety.honda_angle_blocked_frames + 1, HONDA_ANGLE_LOOP_MAX_CARRY + 1);
  } else {
    safety.honda_angle_blocked_frames = 0;
  }

  if (steer_req && violation && (safety.honda_angle_blocked_frames <= HONDA_ANGLE_LOOP_MAX_CARRY)) {
    safety.honda_angle_limiter_min = predicted_min;
    safety.honda_angle_limiter_max = predicted_max;
  } else if (violation || !steer_req) {
    // otherwise restart the limiter range from the wheel: openpilot seeds its limiter from the measured angle while not
    // steering
    honda_angle_limiter_restart();
  } else {
  }

  return violation;
}

static bool honda_tx_hook(const CANPacket_t *msg) {
  const LongitudinalLimits HONDA_BOSCH_LONG_LIMITS = {
    .max_accel = 200,   // accel is used for brakes
    .min_accel = -350,

    .max_gas = 2000,
    .inactive_gas = -30000,
  };

  const LongitudinalLimits HONDA_NIDEC_LONG_LIMITS = {
    .max_gas = 198,  // 0xc6
    .max_brake = 255,

    .inactive_speed = 0,
  };

  bool tx = true;

  unsigned int bus_pt = honda_get_pt_bus();
  unsigned int bus_buttons = (safety_setup.honda_bosch_radarless) ? 2U : bus_pt;  // the camera controls ACC on radarless Bosch cars

  // ACC_HUD: safety check (nidec w/o pedal)
  if (msg_matches(msg, 0x30CU, bus_pt)) {
    uint32_t pcm_speed = GET_BYTES_BE(msg, 0, 2);
    int pcm_gas = (int)msg->data[2];

    const bool speed_violation = longitudinal_speed_checks((int)pcm_speed, HONDA_NIDEC_LONG_LIMITS);
    const bool gas_violation = longitudinal_gas_checks(pcm_gas, HONDA_NIDEC_LONG_LIMITS);
    bool violation = speed_violation || gas_violation;
    if (violation) {
      tx = false;
    }
  }

  // BRAKE: safety check (nidec)
  if (msg_matches(msg, 0x1FAU, bus_pt)) {
    safety.honda_brake = GET_BYTES_BE(msg, 0, 2) >> 6;
    if (safety_setup.honda_nidec_hybrid) {
      safety.honda_brake = (msg->data[6] << 2) | (msg->data[7] >> 6);
    }
    if (longitudinal_brake_checks((int)safety.honda_brake, HONDA_NIDEC_LONG_LIMITS)) {
      tx = false;
    }
    if (safety.honda_fwd_brake) {
      tx = false;
    }

    // AEB: block all actuation. stock AEB messages are forwarded from the camera instead
    bool aeb_req = GET_BIT(msg, 29U);  // AEB_REQ_1
    bool aeb_req_2 = (msg->data[3] & 0x7U) != 0U;  // AEB_REQ_2
    bool aeb_status = (msg->data[5] & 0x3U) != 0U;  // AEB_STATUS
    if (aeb_req || aeb_req_2 || aeb_status) {
      tx = false;
    }
  }

  // BRAKE/GAS: safety check (bosch)
  if (msg_matches(msg, 0x1DFU, bus_pt)) {
    int accel = to_signed(GET_BYTES_BE(msg, 3, 2) >> 5, 11);

    int gas = to_signed(GET_BYTES_BE(msg, 0, 2), 16);

    const bool accel_violation = longitudinal_accel_checks(accel, HONDA_BOSCH_LONG_LIMITS);
    const bool gas_violation = longitudinal_gas_checks(gas, HONDA_BOSCH_LONG_LIMITS);

    // AEB: block all actuation
    const bool aeb_status = GET_BIT(msg, 33U);
    const bool aeb_prepare = GET_BIT(msg, 43U);
    const bool aeb_braking = GET_BIT(msg, 47U);
    bool violation = accel_violation || gas_violation || aeb_status || aeb_prepare || aeb_braking;
    if (violation) {
      tx = false;
    }
  }

  // ACCEL: safety check (radarless)
  if (msg_matches(msg, 0x1C8U, bus_pt)) {
    int accel = to_signed(GET_BYTES_BE(msg, 0, 2) >> 4, 12);

    const bool accel_violation = longitudinal_accel_checks(accel, HONDA_BOSCH_LONG_LIMITS);

    // AEB: block all actuation
    const bool aeb_status = GET_BIT(msg, 33U);
    const bool aeb_prepare = GET_BIT(msg, 43U);
    const bool aeb_braking = GET_BIT(msg, 47U);
    bool violation = accel_violation || aeb_status || aeb_prepare || aeb_braking;
    if (violation) {
      tx = false;
    }
  }

  // STEER: safety check
  if (safety_setup.honda_angle_loop && (msg->addr == 0xE4U)) {
    // Accord angle-loop EPS: 0xE4 carries an angle setpoint
    if (honda_angle_loop_steer_check(msg)) {
      tx = false;
    }
  } else if ((msg->addr == 0xE4U) || (msg->addr == 0x194U)) {
    if (!(safety.controls_allowed || safety.controls_allowed_lateral)) {
      bool steer_applied = (msg->data[0] | msg->data[1]) != 0U;
      if (steer_applied) {
        tx = false;
      }
    }
  } else {
  }

  // Bosch supplemental control check
  if (msg->addr == 0xE5U) {
    if ((GET_BYTES_64_LE(msg, 0, 8) & 0x00FFFFFFFFFFFFFFULL) != 0x0000000010800004ULL) {
      tx = false;
    }
  }

  // FORCE CANCEL: safety check only relevant when spamming the cancel button in Bosch HW
  // ensuring that only the cancel button press is sent (VAL 2) when controls are off.
  // This avoids unintended engagements while still allowing resume spam
  if (msg_matches(msg, 0x296U, bus_buttons) && !safety.controls_allowed) {
    if (((msg->data[0] >> 5) & 0x7U) != 2U) {
      tx = false;
    }
  }

  // Only tester present ("\x02\x3E\x80\x00\x00\x00\x00\x00") allowed on diagnostics address
  if (msg->addr == 0x18DAB0F1U) {
    if (GET_BYTES_64_LE(msg, 0, 8) != 0x0000000000803E02ULL) {
      tx = false;
    }
  }

  // GAS: safety check (interceptor)
  if (msg->addr == 0x200U) {
    if (longitudinal_interceptor_checks(msg)) {
      tx = false;
    }
  }

  return tx;
}

static safety_config honda_nidec_init(uint16_t param) {
  // 0x1FA is dynamically forwarded based on stock AEB
  // 0xE4 is steering on all cars except CRV and RDX, 0x194 for CRV and RDX,
  // 0x1FA is brake control, 0x30C is acc hud, 0x33D is lkas hud
  static const CanMsg HONDA_N_TX_MSGS[] = {HONDA_N_COMMON_TX_MSGS};

  static const CanMsg HONDA_N_INTERCEPTOR_TX_MSGS[] = {
    HONDA_N_COMMON_TX_MSGS
    {0x200, 0, 6, .check_relay = false},
  };

  const uint16_t HONDA_PARAM_NIDEC_ALT = 4;

  const uint16_t HONDA_PARAM_SP_NIDEC_HYBRID = 1;
  const uint16_t HONDA_PARAM_GAS_INTERCEPTOR = 2;

  safety_setup.honda_hw = HONDA_NIDEC;
  safety_setup.honda_alt_brake_msg = false;
  safety_setup.honda_bosch_long = false;
  safety_setup.honda_bosch_radarless = false;
  safety_setup.honda_bosch_canfd = false;
  safety_setup.honda_angle_loop = false;

  safety_config ret;

  bool enable_nidec_alt = GET_FLAG(param, HONDA_PARAM_NIDEC_ALT);

  safety_setup.honda_nidec_hybrid = GET_FLAG(safety_setup.current_safety_param_sp, HONDA_PARAM_SP_NIDEC_HYBRID);
  safety_setup.enable_gas_interceptor = GET_FLAG(safety_setup.current_safety_param_sp, HONDA_PARAM_GAS_INTERCEPTOR);

  if (enable_nidec_alt) {
    // For Nidecs with main on signal on an alternate msg (missing 0x326)
    static const RxCheck honda_nidec_alt_rx_checks[] = {
      HONDA_COMMON_NO_SCM_FEEDBACK_RX_CHECKS(0)
      {.msg = {{0x1FA, 2, 8, 50U, .max_counter = 3U, .ignore_quality_flag = true}, { 0 }, { 0 }}},  // BRAKE_COMMAND
    };

    SET_RX_CHECKS(honda_nidec_alt_rx_checks, ret);
  } else {
    // Nidec includes BRAKE_COMMAND
    static const RxCheck honda_nidec_common_rx_checks[] = {
      HONDA_COMMON_RX_CHECKS(0)
      {.msg = {{0x1FA, 2, 8, 50U, .max_counter = 3U, .ignore_quality_flag = true}, { 0 }, { 0 }}},  // BRAKE_COMMAND
    };

    SET_RX_CHECKS(honda_nidec_common_rx_checks, ret);
  }

  SET_TX_MSGS(HONDA_N_TX_MSGS, ret);

  if (safety_setup.enable_gas_interceptor) {
    if (enable_nidec_alt) {
      static const RxCheck honda_nidec_alt_interceptor_rx_checks[] = {
        HONDA_COMMON_NO_SCM_FEEDBACK_RX_CHECKS(0)
        {.msg = {{0x1FA, 2, 8, 50U, .max_counter = 3U, .ignore_quality_flag = true}, { 0 }, { 0 }}},  // BRAKE_COMMAND
        HONDA_GAS_INTERCEPTOR_ADDR_CHECK
      };

      SET_RX_CHECKS(honda_nidec_alt_interceptor_rx_checks, ret);
    } else {
      static const RxCheck honda_nidec_common_interceptor_rx_checks[] = {
        HONDA_COMMON_RX_CHECKS(0)
        {.msg = {{0x1FA, 2, 8, 50U, .max_counter = 3U, .ignore_quality_flag = true}, { 0 }, { 0 }}},  // BRAKE_COMMAND
        HONDA_GAS_INTERCEPTOR_ADDR_CHECK
      };

      SET_RX_CHECKS(honda_nidec_common_interceptor_rx_checks, ret);
    }

    SET_TX_MSGS(HONDA_N_INTERCEPTOR_TX_MSGS, ret);
  }

  return ret;
}

static safety_config honda_bosch_init(uint16_t param) {
  // Bosch
  static const CanMsg HONDA_BOSCH_TX_MSGS[] = {
    {0xE4, 0, 5, .check_relay = true},
    {0xE5, 0, 8, .check_relay = true},
    {0x296, 1, 4, .check_relay = false},
    {0x33D, 0, 5, .check_relay = true},
    {0x33D, 0, 8, .check_relay = true},
    {0x33DA, 0, 5, .check_relay = true},
    {0x33DB, 0, 8, .check_relay = true},
  };

  // Bosch w/ gas and brakes
  static const CanMsg HONDA_BOSCH_LONG_TX_MSGS[] = {
    {0xE4, 1, 5, .check_relay = true},
    {0x1DF, 1, 8, .check_relay = true},
    {0x1EF, 1, 8, .check_relay = false},
    {0x1FA, 1, 8, .check_relay = false},
    {0x30C, 1, 8, .check_relay = false},
    {0x33D, 1, 5, .check_relay = true},
    {0x33D, 1, 8, .check_relay = true},
    {0x33DA, 1, 5, .check_relay = true},
    {0x33DB, 1, 8, .check_relay = true},
    {0x39F, 1, 8, .check_relay = false},
    {0x18DAB0F1, 1, 8, .check_relay = false},
  };

  // Bosch radarless
  static const CanMsg HONDA_RADARLESS_TX_MSGS[] = {
    {0xE4, 0, 5, .check_relay = true},
    {0x296, 2, 4, .check_relay = false},
    {0x33D, 0, 8, .check_relay = true},
  };

  // Bosch radarless w/ gas and brakes
  static const CanMsg HONDA_RADARLESS_LONG_TX_MSGS[] = {
    {0xE4, 0, 5, .check_relay = true},
    {0x33D, 0, 8, .check_relay = true},
    {0x1C8, 0, 8, .check_relay = true},
    {0x30C, 0, 8, .check_relay = true},
  };

  static const CanMsg HONDA_CANFD_TX_MSGS[] = {
    {0xE4, 0, 5, .check_relay = true},
    {0x296, 0, 4, .check_relay = false},
    {0x33D, 0, 8, .check_relay = true},
  };

  const uint16_t HONDA_PARAM_ALT_BRAKE = 1;
  const uint16_t HONDA_PARAM_RADARLESS = 8;
  const uint16_t HONDA_PARAM_BOSCH_CANFD = 16;
  const uint16_t HONDA_PARAM_EPS_ANGLE_LOOP = 64;  // matches python HondaSafetyFlags.EPS_ANGLE_LOOP

  // Bosch radarless has the powertrain bus on bus 0
  static const RxCheck honda_bosch_pt0_rx_checks[] = {
    HONDA_COMMON_RX_CHECKS(0)
  };

  static const RxCheck honda_bosch_pt0_alt_brake_rx_checks[] = {
    HONDA_COMMON_RX_CHECKS(0)
    HONDA_ALT_BRAKE_ADDR_CHECK(0)
  };

  // Bosch has powertrain on bus 1, verified 0x1A6 does not exist
  static const RxCheck honda_bosch_pt1_rx_checks[] = {
    HONDA_COMMON_RX_CHECKS(1)
  };

  static const RxCheck honda_bosch_pt1_alt_brake_rx_checks[] = {
    HONDA_COMMON_RX_CHECKS(1)
    HONDA_ALT_BRAKE_ADDR_CHECK(1)
  };

  // Accord on the angle-loop EPS firmware (powertrain on bus 1). Without these inputs, the angle never becomes valid
  // and the angle-loop setpoint check allows no steering
  static const RxCheck honda_bosch_pt1_angle_loop_rx_checks[] = {
    HONDA_COMMON_RX_CHECKS(1)
    HONDA_ANGLE_LOOP_RX_CHECKS(1)
  };

  static const RxCheck honda_bosch_pt1_alt_brake_angle_loop_rx_checks[] = {
    HONDA_COMMON_RX_CHECKS(1)
    HONDA_ALT_BRAKE_ADDR_CHECK(1)
    HONDA_ANGLE_LOOP_RX_CHECKS(1)
  };

  safety_setup.honda_hw = HONDA_BOSCH;
  safety_setup.honda_bosch_radarless = GET_FLAG(param, HONDA_PARAM_RADARLESS);
  safety_setup.honda_bosch_canfd = GET_FLAG(param, HONDA_PARAM_BOSCH_CANFD);
  // Checking for alternate brake override from safety parameter
  safety_setup.honda_alt_brake_msg = GET_FLAG(param, HONDA_PARAM_ALT_BRAKE);
  safety_setup.honda_angle_loop = GET_FLAG(param, HONDA_PARAM_EPS_ANGLE_LOOP);

  // radar disabled so allow gas/brakes
#ifdef ALLOW_DEBUG
  const uint16_t HONDA_PARAM_BOSCH_LONG = 2;
  safety_setup.honda_bosch_long = GET_FLAG(param, HONDA_PARAM_BOSCH_LONG);
#endif

  safety_config ret;
  if (safety_setup.honda_bosch_radarless || safety_setup.honda_bosch_canfd) {
    if (safety_setup.honda_alt_brake_msg) {
      SET_RX_CHECKS(honda_bosch_pt0_alt_brake_rx_checks, ret);
    } else {
      SET_RX_CHECKS(honda_bosch_pt0_rx_checks, ret);
    }
  } else if (safety_setup.honda_angle_loop) {
    if (safety_setup.honda_alt_brake_msg) {
      SET_RX_CHECKS(honda_bosch_pt1_alt_brake_angle_loop_rx_checks, ret);
    } else {
      SET_RX_CHECKS(honda_bosch_pt1_angle_loop_rx_checks, ret);
    }
  } else {
   if (safety_setup.honda_alt_brake_msg) {
     SET_RX_CHECKS(honda_bosch_pt1_alt_brake_rx_checks, ret);
   } else {
     SET_RX_CHECKS(honda_bosch_pt1_rx_checks, ret);
   }
  }

  if (safety_setup.honda_bosch_radarless) {
    if (safety_setup.honda_bosch_long) {
      SET_TX_MSGS(HONDA_RADARLESS_LONG_TX_MSGS, ret);
    } else {
      SET_TX_MSGS(HONDA_RADARLESS_TX_MSGS, ret);
    }
  } else if (safety_setup.honda_bosch_canfd) {
    SET_TX_MSGS(HONDA_CANFD_TX_MSGS, ret);
  } else {
    if (safety_setup.honda_bosch_long) {
      SET_TX_MSGS(HONDA_BOSCH_LONG_TX_MSGS, ret);
    } else {
      SET_TX_MSGS(HONDA_BOSCH_TX_MSGS, ret);
    }
  }
  return ret;
}

static bool honda_nidec_fwd_hook(int bus_num, int addr) {
  bool block_msg = false;

  if (bus_num == 2) {
    // forwarded if stock AEB is active
    bool is_brake_msg = addr == 0x1FA;
    block_msg = is_brake_msg && !safety.honda_fwd_brake;
  }

  return block_msg;
}

static const safety_hooks honda_nidec_hooks = {
  .init = honda_nidec_init,
  .rx = honda_rx_hook,
  .tx = honda_tx_hook,
  .fwd = honda_nidec_fwd_hook,
  .get_counter = honda_get_counter,
  .get_checksum = honda_get_checksum,
  .compute_checksum = honda_compute_checksum,
};

static const safety_hooks honda_bosch_hooks = {
  .init = honda_bosch_init,
  .rx = honda_rx_hook,
  .tx = honda_tx_hook,
  .get_counter = honda_get_counter,
  .get_checksum = honda_get_checksum,
  .compute_checksum = honda_compute_checksum,
};

#endif  // SAFETY_MODES_HONDA_H
