import numpy as np
import skfuzzy as fuzz
import matplotlib.pyplot as plt

temp = np.arange(0, 41, 1)
speed = np.arange(0, 101, 1)

temp_low = fuzz.trimf(temp, [0, 0, 20])
temp_med = fuzz.trimf(temp, [15, 25, 35])
temp_high = fuzz.trimf(temp, [30, 40, 40])

speed_slow = fuzz.trimf(speed, [0, 0, 40])
speed_med = fuzz.trimf(speed, [30, 50, 70])
speed_fast = fuzz.trimf(speed, [60, 100, 100])

T = float(input("Enter Temperature (0-40 °C): "))

low_val = fuzz.interp_membership(temp, temp_low, T)
med_val = fuzz.interp_membership(temp, temp_med, T)
high_val = fuzz.interp_membership(temp, temp_high, T)

print("\nFuzzification:")
print("Low:", low_val, "Medium:", med_val, "High:", high_val)

rule1 = low_val
rule2 = med_val
rule3 = high_val

speed_activation_slow = np.fmin(rule1, speed_slow)
speed_activation_med = np.fmin(rule2, speed_med)
speed_activation_fast = np.fmin(rule3, speed_fast)

aggregated = np.fmax(speed_activation_slow,
              np.fmax(speed_activation_med, speed_activation_fast))

fan_speed = fuzz.defuzz(speed, aggregated, 'centroid')

print("\nDefuzzification ")
print("Fan Speed (Centroid Method):", round(fan_speed, 2), "%")


w1, w2, w3 = 30, 60, 90

numerator = (low_val*w1 + med_val*w2 + high_val*w3)
denominator = (low_val + med_val + high_val)

if denominator != 0:
    neuron_output = numerator / denominator
else:
    neuron_output = 0

print("\nFuzzy Neuron Output ")
print("Fan Speed (Fuzzy Neuron):", round(neuron_output, 2), "%")

print("\n Comparison ")
print("Mamdani (Defuzzified):", round(fan_speed, 2), "%")
print("Fuzzy Neuron:", round(neuron_output, 2), "%")

plt.plot(speed, aggregated)
plt.title("Aggregated Output Membership Function")
plt.xlabel("Fan Speed")
plt.ylabel("Membership")
plt.show()

