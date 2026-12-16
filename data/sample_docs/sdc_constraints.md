# SDC Constraints Manual

## Complete Sample SDC File

Below is a complete, copy-pasteable Synopsys Design Constraints (SDC) file for a typical VLSI design:

```sdc
# =============================================================================
# Sample SDC File - VLSI Design Timing Constraints
# =============================================================================

# -----------------------------------------------------------------------------
# Time unit
# -----------------------------------------------------------------------------
set_time_unit -unit 1ns

# -----------------------------------------------------------------------------
# Clock Definitions
# -----------------------------------------------------------------------------

# Primary system clock: 100 MHz (10 ns period)
create_clock -name {clk} -period 10 [get_ports {clk}]

# Generated clock: divide-by-2 from clk
create_generated_clock -name {clk_div2} -divide_by 2 -source [get_ports {clk}] \
    [get_pins {u_divider/q}]

# Generated clock: PLL output (multiply-by-2)
create_generated_clock -name {pll_clk} -multiply_by 2 -source [get_ports {clk}] \
    [get_pins {u_pll/clk_out}]

# -----------------------------------------------------------------------------
# Input Delay Constraints
# -----------------------------------------------------------------------------

# Data inputs relative to clk
set_input_delay -clock {clk} -min -2.0 [get_ports {data_in[*]}]
set_input_delay -clock {clk} -max  2.0 [get_ports {data_in[*]}]

# Control input
set_input_delay -clock {clk} -min -1.5 [get_ports {reset_n}]
set_input_delay -clock {clk} -max  1.5 [get_ports {reset_n}]

# -----------------------------------------------------------------------------
# Output Delay Constraints
# -----------------------------------------------------------------------------

# Data outputs relative to clk
set_output_delay -clock {clk} -min -1.0 [get_ports {data_out[*]}]
set_output_delay -clock {clk} -max  3.0 [get_ports {data_out[*]}]

# Valid signal output
set_output_delay -clock {clk} -min -0.5 [get_ports {valid_out}]
set_output_delay -clock {clk} -max  2.5 [get_ports {valid_out}]

# -----------------------------------------------------------------------------
# Clock Uncertainty
# -----------------------------------------------------------------------------

set_clock_uncertainty -setup 0.1 [get_clocks {clk}]
set_clock_uncertainty -setup 0.15 [get_clocks {pll_clk}]
set_clock_uncertainty -hold 0.05 [get_clocks {clk}]
set_clock_uncertainty -hold 0.05 [get_clocks {pll_clk}]

# -----------------------------------------------------------------------------
# Clock Skew
# -----------------------------------------------------------------------------

set_clock_skew -setup 0.05 [get_clocks {clk}]
set_clock_skew -hold 0.05 [get_clocks {clk}]

# -----------------------------------------------------------------------------
# False Paths
# -----------------------------------------------------------------------------

# Asynchronous reset paths
set_false_path -from [get_ports {reset_n}]

# Test clock domain is asynchronous to functional clocks
set_false_path -from [get_clocks {test_clk}] -to [get_clocks {clk}]
set_false_path -from [get_clocks {clk}] -to [get_clocks {test_clk}]

# Static configuration signals
set_false_path -from [get_ports {config_mode}] -to [all_registers]

# -----------------------------------------------------------------------------
# Multicycle Paths
# -----------------------------------------------------------------------------

# Slow data path: allow 2 cycles for setup
set_multicycle_path -setup 2 -from [get_ports {slow_data_in}] \
    -to [all_registers]
set_multicycle_path -hold 1 -from [get_ports {slow_data_in}] \
    -to [all_registers]

# Cross-clock domain: clk to pll_clk (2 cycles)
set_multicycle_path -setup 2 -from [get_clocks {clk}] -to [get_clocks {pll_clk}]
set_multicycle_path -hold 1 -from [get_clocks {clk}] -to [get_clocks {pll_clk}]

# -----------------------------------------------------------------------------
# Clock Groups
# -----------------------------------------------------------------------------

set_clock_groups -asynchronous -group {test_clk} -group {clk pll_clk}

# -----------------------------------------------------------------------------
# I/O Attributes
# -----------------------------------------------------------------------------

set_driving_cell -cell {BUFX1} [get_ports {data_in[*]}]
set_driving_cell -cell {BUFX1} [get_ports {reset_n}]

set_load -max 15 [get_ports {data_out[*]}]
set_load -max 10 [get_ports {valid_out}]

set_input_transition -max 0.5 [get_ports {data_in[*]}]
set_input_transition -max 0.5 [get_ports {reset_n}]

# -----------------------------------------------------------------------------
# Max/Min Delay Overrides
# -----------------------------------------------------------------------------

set_max_delay -from [get_pins {u_critical_path/D}] \
    -to [get_pins {u_critical_path/Q}] 4.5

set_min_delay -from [get_pins {u_hold_critical/D}] \
    -to [get_pins {u_hold_critical/Q}] 0.8

# =============================================================================
# End of SDC
# =============================================================================
```

## Common SDC Commands

| Command | Purpose |
|---------|---------|
| `create_clock` | Defines a primary clock port with period |
| `create_generated_clock` | Defines derived clocks (PLL output, clock dividers) |
| `set_input_delay` | Specifies data arrival time at inputs relative to clock |
| `set_output_delay` | Specifies required data time at outputs relative to clock |
| `set_clock_uncertainty` | Adds setup/hold uncertainty (jitter) to clocks |
| `set_clock_skew` | Specifies clock skew between launch and capture |
| `set_false_path` | Excludes paths from timing analysis |
| `set_multicycle_path` | Allows multiple cycles for data propagation |
| `set_clock_groups` | Marks clocks as asynchronous or exclusive |
| `set_max_delay` / `set_min_delay` | Overrides default setup/hold limits |
| `set_driving_cell` / `set_load` | Models I/O buffering and capacitive loading |

## Pages

This document spans 12 pages of the SDC Constraints Manual.