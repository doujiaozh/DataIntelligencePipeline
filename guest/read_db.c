static long sys3(long number, long a, long b, long c) {
    register long a0 __asm__("a0") = a;
    register long a1 __asm__("a1") = b;
    register long a2 __asm__("a2") = c;
    register long a7 __asm__("a7") = number;
    __asm__ volatile("ecall" : "+r"(a0) : "r"(a1), "r"(a2), "r"(a7) : "memory");
    return a0;
}

static long sys4(long number, long a, long b, long c, long d) {
    register long a0 __asm__("a0") = a;
    register long a1 __asm__("a1") = b;
    register long a2 __asm__("a2") = c;
    register long a3 __asm__("a3") = d;
    register long a7 __asm__("a7") = number;
    __asm__ volatile("ecall" : "+r"(a0) : "r"(a1), "r"(a2), "r"(a3), "r"(a7) : "memory");
    return a0;
}

static unsigned long text_length(const char *text) {
    unsigned long length = 0;
    while (text[length] != 0) {
        length++;
    }
    return length;
}

static void write_text(const char *text) {
    sys3(64, 1, (long)text, (long)text_length(text));
}

static const char db_key[] = "pipeline:ai_result";
static char db_value[2048];

__asm__(
    ".section .text.start,\"ax\"\n"
    ".globl _start\n"
    "_start:\n"
    "la gp, __global_pointer$\n"
    "li sp, 0x003FFFF0\n"
    "call guest_main\n"
    "li a7, 93\n"
    "ecall\n"
);

void guest_main(void) {
    write_text("RISC-V guest: query MiniDB through ecall 1024\n");
    write_text("RISC-V guest: key pipeline:ai_result\n");
    long length = sys4(1024, (long)db_key, (long)(sizeof(db_key) - 1), (long)db_value, (long)sizeof(db_value));
    if (length < 0) {
        if (length == -2) {
            write_text("DB_KEY_NOT_FOUND\n");
        } else if (length == -3) {
            write_text("DB_VALUE_TOO_LARGE\n");
        } else {
            write_text("DB_READ_ERROR\n");
        }
        write_text("RISC-V guest: read failed\n");
        sys3(93, 1, 0, 0);
    }
    write_text("AI_RESULT_BEGIN\n");
    sys3(64, 1, (long)db_value, length);
    write_text("\nAI_RESULT_END\n");
    write_text("RISC-V guest: read complete\n");
    sys3(93, 0, 0, 0);
}
