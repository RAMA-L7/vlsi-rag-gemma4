# Verilog Coding Guidelines

## Synthesizable Constructs
Use only synthesizable Verilog constructs for RTL design:
- Always blocks with blocking (=) for combinational logic
- Always blocks with nonblocking (<=) for sequential logic
- Continuous assignments (assign) for simple combinational logic
- Case, if-else, and for loops (synthesizable when bounds are constant)

## Nonblocking vs Blocking
- Use nonblocking (<=) for sequential (clocked) logic to avoid race conditions
- Use blocking (=) for combinational logic within always blocks
- Never mix blocking and nonblocking in the same always block

## Clocking
- Use a single clock domain where possible
- Name clocks with suffix `_clk` (e.g., `clk`, `rst_clk`)
- Use active-low reset with suffix `_rst_n`
- Reset all sequential elements

## State Machines
- Use one-hot or binary encoding
- Separate state register, next-state logic, and output logic
- Include a default state to handle illegal states

## Example: D Flip-Flop
```verilog
module dff (
    input  wire clk,
    input  wire rst_n,
    input  wire d,
    output reg  q
);
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            q <= 1'b0;
        else
            q <= d;
    end
endmodule
```

## Pages
This document spans 14 pages of the Verilog Coding Guidelines.