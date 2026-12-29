#ifndef HELIX_PLATFORM_CLI_H
#define HELIX_PLATFORM_CLI_H

#ifdef __cplusplus
extern "C" {
#endif

/* Returns 1 if argv[1] was handled by the Helix 4.2 platform CLI (exit code in *out_rc).
 * Returns 0 to let legacy direct-GGUF helix_cli.c handle the command. */
int helix_platform_cli_dispatch(int argc, char** argv, int* out_rc);

#ifdef __cplusplus
}
#endif

#endif /* HELIX_PLATFORM_CLI_H */
