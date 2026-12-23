CC ?= cc
CFLAGS ?= -std=c11 -O2 -Wall -Wextra -Werror
LDFLAGS ?= -ldl -lm

SRCS = zeroc.c zero_lexer_parser.c zero_verify_native.c zero_codegen_native.c

all: zeroc

zeroc: $(SRCS) zero_ast.h zero_z3_dyn.h
	$(CC) $(CFLAGS) $(SRCS) -o zeroc $(LDFLAGS)

clean:
	rm -f zeroc zeroc.exe *.o
