# SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
CC      ?= gcc
ORT_DIR ?= /usr/local
CFLAGS  ?= -O3 -std=gnu11 -Wall -Wextra -Wno-unused-parameter -I$(ORT_DIR)/include
LDFLAGS ?= -L$(ORT_DIR)/lib -Wl,-rpath,$(ORT_DIR)/lib -lonnxruntime -lm

SRCS = pvoice.c g2p.c prime_tts_v3.c main.c
OBJS = $(SRCS:.c=.o)
TARGET = prime_tts_v3

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CC) $(CFLAGS) -o $@ $(OBJS) $(LDFLAGS)

%.o: %.c prime_tts_v3.h
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(OBJS) $(TARGET)
