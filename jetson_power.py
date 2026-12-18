"""Read the INA3221 module power rail on Jetson Orin Nano and Orin NX."""

from pathlib import Path


class JetsonPowerMonitor:
    sample_interval = 0.5
    limited_interval = 0.2

    def __init__(self, target_watts, hwmon_root=Path('/sys/bus/i2c/drivers/ina3221/1-0040/hwmon')):
        self.target_watts = target_watts
        self.watts = None
        self.average_watts = None
        self.limited = False
        self.next_sample = float('-inf')
        try:
            for label in hwmon_root.glob('hwmon*/in1_label'):
                if label.read_text(encoding='ascii').strip() == 'VDD_IN':
                    self.voltage = label.with_name('in1_input')
                    self.current = label.with_name('curr1_input')
                    return
        except OSError as error:
            raise RuntimeError('Cannot read the Jetson INA3221 rail label.') from error
        raise RuntimeError('Jetson INA3221 VDD_IN power sensor was not found.')

    def sample(self, now):
        if now < self.next_sample:
            return
        try:
            millivolts = int(self.voltage.read_text(encoding='ascii'))
            milliamps = int(self.current.read_text(encoding='ascii'))
        except (OSError, ValueError) as error:
            raise RuntimeError('Cannot read voltage and current from Jetson VDD_IN.') from error
        if millivolts <= 0 or milliamps < 0:
            raise RuntimeError('Jetson VDD_IN returned an invalid voltage or current.')
        self.watts = millivolts * milliamps / 1_000_000
        if self.average_watts is None:
            self.average_watts = self.watts
        else:
            self.average_watts += 0.4 * (self.watts - self.average_watts)
        self.next_sample = now + self.sample_interval
        if self.target_watts > 0:
            margin = min(0.5, self.target_watts * 0.1)
            threshold = self.target_watts - margin if self.limited else self.target_watts
            self.limited = self.average_watts >= threshold

    def status(self):
        reading = f'Jetson VDD_IN {self.watts:.1f} W | avg {self.average_watts:.1f} W'
        if self.target_watts == 0:
            return reading + ' | monitor'
        mode = f'CNN max {1 / self.limited_interval:g} Hz' if self.limited else 'CNN every frame'
        return f'{reading} | target {self.target_watts:g} W | {mode}'
