# ALCYONE Vivado Platform - AMD Versal VCK190
# Target: xcvc1902-vsvd1760-2MP-e-S

create_bd_design "alcyone_platform"

# ========== CIPS (Core IP) ==========
create_bd_cell -type ip -vlnv xilinx.com:ip:versal_cips:2.0 cips_0

# Configure CIPS
set_property -dict [list \
  CONFIG.CIPS_NOC_IP {TRUE} \
  CONFIG.CIPS_DDRMC_IP {TRUE} \
  CONFIG.CIPS_GEM_IP {TRUE} \
  CONFIG.CIPS_USB_IP {FALSE} \
  CONFIG.CIPS_PCIE_IP {FALSE} \
  CONFIG.CIPS_SATA_IP {FALSE} \
  CONFIG.CIPS_DISPLAY_IP {FALSE} \
  CONFIG.CIPS_SD_IO {TRUE} \
  CONFIG.CIPS_I2C_IO {TRUE} \
  CONFIG.CIPS_SPI_IO {TRUE} \
  CONFIG.CIPS_CAN_IO {TRUE} \
  CONFIG.CIPS_UART_IO {TRUE} \
  CONFIG.CIPS_GPIO_IO {TRUE} \
  CONFIG.CIPS_QSPI_IO {FALSE} \
  CONFIG.CIPS_OSPI_IO {FALSE} \
  CONFIG.PL_CLK0_FREQ {100.0} \
  CONFIG.PL_CLK1_FREQ {500.0} \
  CONFIG.PL_CLK2_FREQ {200.0} \
  CONFIG.PL_CLK3_FREQ {400.0} \
] [get_bd_cells cips_0]

# ========== NoC (Network on Chip) ==========
create_bd_cell -type ip -vlnv xilinx.com:ip:versal_noc:1.0 noc_0

# ========== AI Engine ==========
create_bd_cell -type ip -vlnv xilinx.com:ip:versal_aie:1.0 aie_0
set_property -dict [list \
  CONFIG.AIE_COLUMNS {8} \
  CONFIG.AIE_ROWS {50} \
  CONFIG.AIE_PLL_FREQ {1000.0} \
] [get_bd_cells aie_0]

# ========== DDR4 Memory Controller ==========
create_bd_cell -type ip -vlnv xilinx.com:ip:versal_ddr4:1.0 ddr4_0
set_property -dict [list \
  CONFIG.DDR4_SPEED {3200} \
  CONFIG.DDR4_CAPACITY {8GB} \
  CONFIG.DDR4_DATA_WIDTH {64} \
] [get_bd_cells ddr4_0]

# ========== GTY Transceivers (ADC/DAC) ==========
create_bd_cell -type ip -vlnv xilinx.com:ip:versal_gty:1.0 gty_quad_0
set_property -dict [list \
  CONFIG.GTY_QUAD_COUNT {1} \
  CONFIG.GTY_LINE_RATE {12.5} \
  CONFIG.GTY_REFCLK_FREQ {156.25} \
] [get_bd_cells gty_quad_0]

# ========== PL GPIO (Coil Drivers / Mirnov Probes) ==========
create_bd_cell -type ip -vlnv xilinx.com:ip:versal_gpio:1.0 gpio_mirnov
set_property -dict [list \
  CONFIG.GPIO_WIDTH {32} \
  CONFIG.GPIO_DIRECTION {INPUT} \
] [get_bd_cells gpio_mirnov]

create_bd_cell -type ip -vlnv xilinx.com:ip:versal_gpio:1.0 gpio_coil
set_property -dict [list \
  CONFIG.GPIO_WIDTH {6} \
  CONFIG.GPIO_DIRECTION {OUTPUT} \
] [get_bd_cells gpio_coil]

# ========== AXI Interconnect ==========
create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 axi_interconnect_0
set_property -dict [list \
  CONFIG.NUM_SI {4} \
  CONFIG.NUM_MI {2} \
] [get_bd_cells axi_interconnect_0]

# ========== Connections ==========
# CIPS -> NoC
connect_bd_intf_net [get_bd_intf_pins cips_0/NOC] [get_bd_intf_pins noc_0/S00_AXI]

# CIPS -> DDR4
connect_bd_intf_net [get_bd_intf_pins cips_0/DDRMC] [get_bd_intf_pins ddr4_0/S_AXI]

# CIPS -> AI Engine
connect_bd_intf_net [get_bd_intf_pins cips_0/AIE] [get_bd_intf_pins aie_0/S_AXI]

# CIPS -> GPIO Mirnov
connect_bd_intf_net [get_bd_intf_pins cips_0/GPIO_MIRNOV] [get_bd_intf_pins gpio_mirnov/S_AXI]

# CIPS -> GPIO Coil
connect_bd_intf_net [get_bd_intf_pins cips_0/GPIO_COIL] [get_bd_intf_pins gpio_coil/S_AXI]

# CIPS -> AXI Interconnect
connect_bd_intf_net [get_bd_intf_pins cips_0/PL_PS_IRQ] [get_bd_intf_pins axi_interconnect_0/S00_AXI]

# NoC -> AI Engine
connect_bd_intf_net [get_bd_intf_pins noc_0/M00_AXI] [get_bd_intf_pins aie_0/M_AXI]

# NoC -> DDR4
connect_bd_intf_net [get_bd_intf_pins noc_0/M01_AXI] [get_bd_intf_pins ddr4_0/M_AXI]

# ========== Clocking ==========
set_property CONFIG.FREQ_HZ 100000000 [get_bd_ports pl_clk0]
set_property CONFIG.FREQ_HZ 500000000 [get_bd_ports pl_clk1]
set_property CONFIG.FREQ_HZ 200000000 [get_bd_ports pl_clk2]
set_property CONFIG.FREQ_HZ 400000000 [get_bd_ports pl_clk3]

# ========== Address Assignment ==========
assign_bd_address

# ========== Validation ==========
validate_bd_design

# ========== Generate Output Products ==========
generate_target all [get_files alcyone_platform.bd]

# ========== Export XSA ==========
write_hw_platform -fixed -include_bit -force -overwrite ./alcyone_platform.xsa

exit