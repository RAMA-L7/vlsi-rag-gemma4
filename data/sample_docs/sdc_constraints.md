# SDC Constraints Manual

## Clock Constraints
create_clock -period 10.0 -name clk [get_ports clk]. The clock period defines the maximum allowable delay for synchronous paths.

## Input/Output Delay
set_input_delay and set_output_delay define external input/output timing relative to the clock. Missing constraints cause inaccurate timing reports.

## False Path
set_false_path -from [get_ports reset] -to [get_pins *D*]. False paths are excluded from timing analysis and are not checked for setup or hold.

## Multicycle Path
set_multicycle_path 2 -start -end defines a path that may take two clock cycles. Commonly used for slow control paths crossing clock domains.

## Pages
This document spans 5 pages of the SDC Constraints Manual.
