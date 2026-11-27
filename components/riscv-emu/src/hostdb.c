#include "hostdb.h"

#include "minidb.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static minidb *database = NULL;

static int open_database(void) {
    const char *path = getenv("MINIDB_PATH");
    if (path == NULL || path[0] == '\0') {
        path = "data/minidb";
    }
    if (database != NULL) {
        return 0;
    }
    database = db_open(path, NULL);
    if (database == NULL) {
        fprintf(stderr, "hostdb: cannot open MiniDB at %s\n", path);
        return -1;
    }
    fprintf(stderr, "hostdb: MiniDB opened at %s\n", path);
    return 0;
}

int rv32_host_db_read(const char *key, size_t key_length, void *destination, size_t capacity,
                      size_t *value_length) {
    char *value = NULL;
    size_t length = 0;
    int status;

    if (key == NULL || destination == NULL || value_length == NULL) {
        return -1;
    }
    if (open_database() != 0) {
        return -1;
    }
    status = db_get(database, key, key_length, &value, &length);
    if (status == DB_NOT_FOUND) {
        return -2;
    }
    if (status != DB_OK || value == NULL) {
        return -1;
    }
    if (length > capacity) {
        db_free_value(value);
        return -3;
    }
    if (length != 0) {
        memcpy(destination, value, length);
    }
    db_free_value(value);
    *value_length = length;
    return 0;
}
