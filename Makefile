CC:=gcc
LDFLAGS:=-lm
EXEC:=model

.PHONY: clean

all: $(EXEC)

$(EXEC): main.c arena.c prng.c matrix.c model.c 
	$(CC) $^ -o $@ $(LDFLAGS)

clean:
	rm -rf $(EXEC)