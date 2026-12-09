# SPDX-License-Identifier: GPL-2.0
# Portable Out-of-Tree Makefile for Jetson Orin Nano (L4T R36.x) Dual IMX219 KMD

KVER         ?= $(shell uname -r)
KDIR         ?= /lib/modules/$(KVER)/build
OOT_DIR      ?= /usr/src/nvidia/nvidia-oot
DTBO_NAME    := tegra234-p3767-camera-p3768-imx219-dual-wide-tele
DTS_FILE     := dts/$(DTBO_NAME).dts
DTBO_FILE    := dts/$(DTBO_NAME).dtbo

# Kbuild section
obj-m        := nv_imx219.o
nv_imx219-y  := src/nv_imx219.o
ccflags-y    += -I$(OOT_DIR)/include -I$(M)/src -I$(M)/../common/include

.PHONY: all module dtbo clean info

all: module dtbo

info:
	@echo "KVER     = $(KVER)"
	@echo "KDIR     = $(KDIR)"
	@echo "OOT_DIR  = $(OOT_DIR)"
	@echo "DTBO     = $(DTBO_FILE)"

module:
	@test -d "$(KDIR)" || (echo "ERROR: Kernel build dir not found: $(KDIR)" && exit 1)
	@test -f "$(OOT_DIR)/Module.symvers" || (echo "ERROR: OOT Module.symvers not found: $(OOT_DIR)/Module.symvers" && exit 1)
	$(MAKE) -C "$(KDIR)" M="$(CURDIR)" KBUILD_EXTRA_SYMBOLS="$(OOT_DIR)/Module.symvers" modules

dtbo: $(DTBO_FILE)

$(DTBO_FILE): $(DTS_FILE)
	dtc -@ -I dts -O dtb \
		-Wno-unit_address_vs_reg \
		-Wno-reg_format \
		-Wno-avoid_default_addr_size \
		-Wno-gpios_property \
		-Wno-graph_child_address \
		-Wno-i2c_bus_bridge \
		-Wno-i2c_bus_reg \
		-Wno-spi_bus_reg \
		-o "$(DTBO_FILE)" "$(DTS_FILE)"

clean:
	$(MAKE) -C "$(KDIR)" M="$(CURDIR)" clean
	rm -f "$(DTBO_FILE)"
