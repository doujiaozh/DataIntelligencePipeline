#include "minidb.h"

extern "C" {
#include "tinygpt.h"
}

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <direct.h>
#include <string>
#include <vector>
#include <windows.h>

static const char *kPromptKey = "pipeline:prompt";
static const char *kResultKey = "pipeline:ai_result";
static const char *kMetaKey = "pipeline:ai_meta";
static const char *kDefaultPrompt = "The future of artificial intelligence is";

static std::string env_string(const char *name, const char *fallback) {
    const char *value = std::getenv(name);
    if (value == NULL || value[0] == '\0') {
        return std::string(fallback);
    }
    return std::string(value);
}

static unsigned long long hash_bytes(const unsigned char *data, size_t length) {
    unsigned long long hash = 1469598103934665603ULL;
    for (size_t index = 0; index < length; index++) {
        hash ^= (unsigned long long)data[index];
        hash *= 1099511628211ULL;
    }
    return hash;
}

static bool file_exists(const std::string &path) {
    FILE *file = std::fopen(path.c_str(), "rb");
    if (file == NULL) {
        return false;
    }
    std::fclose(file);
    return true;
}

static bool read_whole_file(const std::string &path, std::string &data) {
    FILE *file = std::fopen(path.c_str(), "rb");
    if (file == NULL) {
        return false;
    }
    if (std::fseek(file, 0L, SEEK_END) != 0) {
        std::fclose(file);
        return false;
    }
    long size = std::ftell(file);
    if (size < 0L) {
        std::fclose(file);
        return false;
    }
    std::rewind(file);
    data.assign((size_t)size, '\0');
    if (size > 0L) {
        size_t read = std::fread(&data[0], 1, (size_t)size, file);
        if (read != (size_t)size) {
            std::fclose(file);
            return false;
        }
    }
    std::fclose(file);
    return true;
}

static bool write_whole_file(const std::string &path, const std::string &data) {
    FILE *file = std::fopen(path.c_str(), "wb");
    if (file == NULL) {
        return false;
    }
    bool ok = true;
    if (!data.empty()) {
        ok = std::fwrite(data.data(), 1, data.size(), file) == data.size();
    }
    if (std::fclose(file) != 0) {
        ok = false;
    }
    return ok;
}

static int db_read(minidb *database, const char *key, std::string &value) {
    char *raw = NULL;
    size_t length = 0;
    int status = db_get(database, key, std::strlen(key), &raw, &length);
    if (status == DB_OK && raw != NULL) {
        value.assign(raw, length);
        db_free_value(raw);
    }
    return status;
}

static std::string quoted(const std::string &value) {
    return std::string("\"") + value + std::string("\"");
}

static int run_guest(const std::string &emulator, const std::string &guest,
                     const std::string &output_path, bool &started, DWORD &error_code) {
    SECURITY_ATTRIBUTES attributes;
    attributes.nLength = sizeof(attributes);
    attributes.lpSecurityDescriptor = NULL;
    attributes.bInheritHandle = TRUE;
    HANDLE output = CreateFileA(output_path.c_str(), GENERIC_WRITE, FILE_SHARE_READ, &attributes,
                               CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (output == INVALID_HANDLE_VALUE) {
        error_code = GetLastError();
        started = false;
        return -1;
    }
    STARTUPINFOA startup;
    ZeroMemory(&startup, sizeof(startup));
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    startup.hStdOutput = output;
    startup.hStdError = output;
    PROCESS_INFORMATION process;
    ZeroMemory(&process, sizeof(process));
    std::string command = quoted(emulator) + " " + quoted(guest);
    std::vector<char> buffer(command.begin(), command.end());
    buffer.push_back('\0');
    BOOL created = CreateProcessA(NULL, buffer.data(), NULL, NULL, TRUE, 0, NULL, NULL, &startup,
                                  &process);
    CloseHandle(output);
    if (!created) {
        error_code = GetLastError();
        started = false;
        return -1;
    }
    started = true;
    WaitForSingleObject(process.hProcess, INFINITE);
    DWORD exit_code = 0;
    GetExitCodeProcess(process.hProcess, &exit_code);
    CloseHandle(process.hProcess);
    CloseHandle(process.hThread);
    return (int)exit_code;
}

static void print_value(const std::string &label, const std::string &value) {
    std::printf("%s bytes=%llu fnv1a=%016llx\n", label.c_str(),
                (unsigned long long)value.size(),
                hash_bytes((const unsigned char *)value.data(), value.size()));
    if (!value.empty()) {
        std::fwrite(value.data(), 1, value.size(), stdout);
        std::printf("\n");
    }
}

static int finish_failure(const char *message) {
    std::printf("RESULT=FAIL reason=%s\n", message);
    return 1;
}

int main(int argc, char **argv) {
    (void)argc;
    (void)argv;
    std::setvbuf(stdout, NULL, _IONBF, 0);
    std::setvbuf(stderr, NULL, _IONBF, 0);
    std::string db_path = env_string("PIPELINE_DB", "data/minidb");
    std::string assets = env_string("PIPELINE_ASSETS", "components/tinygpt-c/assets");
    std::string export_path = env_string("PIPELINE_EXPORT", "data/ai_result.bin");
    std::string model_path = assets + "/model.bin";
    std::string vocab_path = assets + "/vocab.json";
    std::string merges_path = assets + "/merges.txt";

    std::printf("pipeline bridge: MiniDB -> TinyGPT-C -> MiniDB -> RISC-V\n");
    std::printf("database path: %s\n", db_path.c_str());

    minidb_options options;
    db_options_init(&options);
    options.sync_on_write = 1;
    minidb *database = db_open(db_path.c_str(), &options);
    if (database == NULL) {
        std::printf("DB_OPEN=FAIL\n");
        return finish_failure("database_open");
    }
    std::printf("DB_OPEN=OK\n");

    std::string prompt;
    int status = db_read(database, kPromptKey, prompt);
    bool seeded = false;
    if (status == DB_NOT_FOUND) {
        std::string default_prompt = env_string("PIPELINE_PROMPT", kDefaultPrompt);
        if (db_put(database, kPromptKey, std::strlen(kPromptKey), default_prompt.data(),
                   default_prompt.size()) != DB_OK) {
            db_close(database);
            return finish_failure("prompt_seed");
        }
        status = db_read(database, kPromptKey, prompt);
        seeded = true;
    }
    if (status != DB_OK) {
        db_close(database);
        return finish_failure("prompt_read");
    }
    std::printf("STAGE=1 STATUS=OK PROMPT_KEY=%s SOURCE=%s\n", kPromptKey,
                seeded ? "created" : "stored");
    std::string label = "prompt";
    print_value(label, prompt);

    if (!file_exists(model_path)) {
        db_close(database);
        std::printf("MODEL_PATH=%s\n", model_path.c_str());
        return finish_failure("model_missing");
    }

    TGPTTokenizer tokenizer;
    std::memset(&tokenizer, 0, sizeof(tokenizer));
    if (!tgpt_tokenizer_load(&tokenizer, vocab_path.c_str(), merges_path.c_str())) {
        db_close(database);
        return finish_failure("tokenizer_load");
    }
    TGPTModel model;
    std::memset(&model, 0, sizeof(model));
    if (!tgpt_load_model(&model, model_path.c_str())) {
        tgpt_tokenizer_free(&tokenizer);
        db_close(database);
        return finish_failure("model_load");
    }
    model.rng = 1234ULL;
    std::printf("MODEL_LOADED layers=%d heads=%d embd=%d ctx=%d vocab=%d\n", model.cfg.n_layer,
                model.cfg.n_head, model.cfg.n_embd, model.cfg.n_ctx, model.cfg.vocab_size);

    int requested_tokens = std::atoi(env_string("PIPELINE_TOKENS", "24").c_str());
    if (requested_tokens < 1) {
        requested_tokens = 24;
    }

    int prompt_capacity = (int)prompt.size() + 8;
    std::vector<int> ids((size_t)prompt_capacity);
    int prompt_tokens = tgpt_encode(&tokenizer, prompt.c_str(), ids.data(), prompt_capacity);
    if (prompt_tokens < 0) {
        tgpt_free_model(&model);
        tgpt_tokenizer_free(&tokenizer);
        db_close(database);
        return finish_failure("tokenize");
    }
    if (prompt_tokens == 0) {
        ids[0] = TGPT_EOT;
        prompt_tokens = 1;
    }
    if (prompt_tokens >= model.cfg.n_ctx) {
        tgpt_free_model(&model);
        tgpt_tokenizer_free(&tokenizer);
        db_close(database);
        return finish_failure("prompt_exceeds_context");
    }
    int room = model.cfg.n_ctx - prompt_tokens;
    int generate_tokens = requested_tokens < room ? requested_tokens : room;
    if (generate_tokens < 1) {
        tgpt_free_model(&model);
        tgpt_tokenizer_free(&tokenizer);
        db_close(database);
        return finish_failure("no_generation_room");
    }
    ids.resize((size_t)prompt_tokens + (size_t)generate_tokens + 1u);

    tgpt_reset_cache(&model);
    clock_t start = clock();
    for (int index = 0; index < prompt_tokens; index++) {
        if (!tgpt_forward(&model, ids[(size_t)index], index)) {
            tgpt_free_model(&model);
            tgpt_tokenizer_free(&tokenizer);
            db_close(database);
            return finish_failure("forward_prompt");
        }
    }
    int produced = 0;
    for (int step = 0; step < generate_tokens; step++) {
        int next = tgpt_sample(&model, 0.8f, 40, 0.95f);
        if (next < 0 || next >= model.cfg.vocab_size) {
            break;
        }
        if (next == TGPT_EOT) {
            break;
        }
        ids[(size_t)prompt_tokens + (size_t)produced] = next;
        produced++;
        if (produced >= generate_tokens) {
            break;
        }
        if (!tgpt_forward(&model, next, prompt_tokens + produced - 1)) {
            break;
        }
    }
    clock_t finish = clock();
    double elapsed = (double)(finish - start) / (double)CLOCKS_PER_SEC;
    if (produced < 1) {
        tgpt_free_model(&model);
        tgpt_tokenizer_free(&tokenizer);
        db_close(database);
        return finish_failure("empty_generation");
    }
    size_t capacity = (size_t)produced * (size_t)(tokenizer.max_token_len > 0 ? tokenizer.max_token_len : 8) + 1u;
    std::vector<char> decoded(capacity);
    int decoded_length = tgpt_decode(&tokenizer, ids.data() + prompt_tokens, produced, decoded.data(),
                                     (int)decoded.size());
    if (decoded_length < 0) {
        tgpt_free_model(&model);
        tgpt_tokenizer_free(&tokenizer);
        db_close(database);
        return finish_failure("decode");
    }
    std::string generated(decoded.data(), (size_t)decoded_length);
    tgpt_free_model(&model);
    tgpt_tokenizer_free(&tokenizer);

    std::printf("STAGE=2 STATUS=OK ENGINE=TinyGPT-C TOKENS=%d BYTES=%llu SECONDS=%.3f\n", produced,
                (unsigned long long)generated.size(), elapsed);
    print_value("generated", generated);

    if (generated.empty()) {
        db_close(database);
        return finish_failure("generated_empty");
    }
    if (db_put(database, kResultKey, std::strlen(kResultKey), generated.data(), generated.size()) !=
        DB_OK) {
        db_close(database);
        return finish_failure("result_write");
    }
    std::string verified;
    if (db_read(database, kResultKey, verified) != DB_OK || verified != generated) {
        db_close(database);
        return finish_failure("result_verify");
    }
    char meta[256];
    std::snprintf(meta, sizeof(meta), "tokens=%d produced=%d seed=1234 bytes=%llu fnv1a=%016llx",
                  generate_tokens, produced, (unsigned long long)generated.size(),
                  hash_bytes((const unsigned char *)generated.data(), generated.size()));
    if (db_put(database, kMetaKey, std::strlen(kMetaKey), meta, std::strlen(meta)) != DB_OK) {
        db_close(database);
        return finish_failure("meta_write");
    }
    if (db_flush(database) != DB_OK) {
        db_close(database);
        return finish_failure("flush");
    }
    if (!write_whole_file(export_path, generated)) {
        db_close(database);
        std::printf("EXPORT_PATH=%s\n", export_path.c_str());
        return finish_failure("export_write");
    }
    std::printf("STAGE=3 STATUS=OK KEY=%s BYTES=%llu VERIFIED=yes EXPORT=%s\n", kResultKey,
                (unsigned long long)generated.size(), export_path.c_str());
    std::printf("STAGE=3 FNV1A=%016llx\n",
                hash_bytes((const unsigned char *)generated.data(), generated.size()));
    std::fflush(stdout);
    db_close(database);
    std::printf("DB_CLOSE=OK\n");
    std::fflush(stdout);

    std::string emulator = env_string("PIPELINE_EMU", "build/riscv-emu/rv32emu.exe");
    std::string guest = env_string("PIPELINE_GUEST", "build/guest/read_db.bin");
    std::string output_path = env_string("PIPELINE_RV_OUTPUT", "data/rv_output.txt");
    if (!file_exists(emulator) || !file_exists(guest)) {
        std::printf("EMULATOR=%s\n", emulator.c_str());
        std::printf("GUEST=%s\n", guest.c_str());
        return finish_failure("emulator_or_guest_missing");
    }
    char full_db[4096];
    if (_fullpath(full_db, db_path.c_str(), sizeof(full_db)) != NULL) {
        _putenv_s("MINIDB_PATH", full_db);
    }
    _mkdir("data");
    std::printf("STAGE=4 RUNNING emulator=%s guest=%s\n", emulator.c_str(), guest.c_str());
    std::fflush(stdout);
    bool started = false;
    DWORD launch_error = 0;
    int exit_code = run_guest(emulator, guest, output_path, started, launch_error);
    std::printf("STAGE=4 LAUNCH=%s EXIT_CODE=%d ERROR=%lu\n", started ? "OK" : "FAIL", exit_code,
                (unsigned long)launch_error);
    std::fflush(stdout);
    if (!started) {
        return finish_failure("emulator_launch");
    }
    std::string output;
    if (!read_whole_file(output_path, output)) {
        return finish_failure("emulator_output_missing");
    }
    std::printf("EMULATOR_OUTPUT_BEGIN\n");
    if (!output.empty()) {
        std::fwrite(output.data(), 1, output.size(), stdout);
    }
    std::printf("EMULATOR_OUTPUT_END\n");

    const std::string begin_marker = "AI_RESULT_BEGIN\n";
    const std::string end_marker = "\nAI_RESULT_END\n";
    size_t begin = output.find(begin_marker);
    size_t end = output.find(end_marker);
    if (begin == std::string::npos || end == std::string::npos || end < begin) {
        std::printf("STAGE=4 STATUS=FAIL reason=marker_missing\n");
        return 1;
    }
    begin += begin_marker.size();
    std::string returned = output.substr(begin, end - begin);
    bool matches = returned == generated;
    std::printf("STAGE=4 STATUS=%s EXIT_CODE=%d BYTES=%llu MATCH=%s MODEL_OUTPUT_FNV1A=%016llx\n",
                matches && exit_code == 0 ? "OK" : "FAIL", exit_code,
                (unsigned long long)returned.size(), matches ? "yes" : "no",
                hash_bytes((const unsigned char *)returned.data(), returned.size()));
    if (!matches) {
        return 1;
    }
    if (exit_code != 0) {
        return 1;
    }
    std::printf("PIPELINE=COMPLETE\n");
    return 0;
}
