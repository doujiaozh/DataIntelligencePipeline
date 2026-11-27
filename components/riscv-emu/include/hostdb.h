#ifndef HOSTDB_H
#define HOSTDB_H

#include <stddef.h>

int rv32_host_db_read(const char *key, size_t key_length, void *destination, size_t capacity,
                      size_t *value_length);

#endif
