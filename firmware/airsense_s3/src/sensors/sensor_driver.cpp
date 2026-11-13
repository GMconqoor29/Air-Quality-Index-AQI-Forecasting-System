#include "sensors/sensor_driver.h"

const char *sensorStatusName(SensorStatus status) {
  switch (status) {
    case SensorStatus::VALID:
      return "VALID";
    case SensorStatus::WARMING_UP:
      return "WARMING_UP";
    case SensorStatus::INVALID:
      return "INVALID";
    case SensorStatus::UNAVAILABLE:
      return "UNAVAILABLE";
  }
  return "UNAVAILABLE";
}

void SensorSample::addChannel(const char *name, float value, bool valid) {
  if (channelCount >= MAX_SENSOR_CHANNELS) {
    return;
  }
  ChannelReading &channel = channels[channelCount];
  channel.name = name;
  channel.value = value;
  channel.valid = valid && !isnan(value);
  channelCount++;
}

void SensorSample::fail(SensorStatus failureStatus, const char *errorCode) {
  status = failureStatus;
  error = errorCode;
  for (uint8_t i = 0; i < channelCount; i++) {
    channels[i].valid = false;
  }
}
