#include <stdio.h>
#include <stdlib.h>

#include "hello_result.h"

int main(int argc, char** argv)
{
    if (argc < 3) { return -4; }

    FILE* fp = fopen(argv[1], "r");
    if (!fp) { return -3; }

    char name_buffer[1024];
    int matched = fscanf(fp, "%1023s", name_buffer);
    fclose(fp);
    if (matched != 1) { return -3; }

    char* result = Greeting(name_buffer);
    if (!result) { return -2; }

    FILE* out = fopen(argv[2], "w");
    if (!out) {
        free(result);
        return -1;
    }
    fprintf(out, "%s", result);
    fclose(out);

    free(result);
    return 0;
}
