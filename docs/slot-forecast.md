# Tree slots, building forecast for #57

On synthetic boxes ground, compare 50 years of all raw fields at fixed
3,072 slots with fitting and with pooled storms, seeds 1, 2 and 3.
Expect zero unequal entries in each pair. A wood using about 690 slots
should start at 768 and take about a quarter of the fixed step time
after compilation. Timing is descriptive on a shared CPU.

Keep fitting optional. Give tree draws a fixed class stride matching
the 3,072-slot reference. Expect old tree draws above class zero at
other widths to change. Keep draws for other processes and bins intact.
