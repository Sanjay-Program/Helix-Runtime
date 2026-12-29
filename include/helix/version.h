#ifndef HELIX_VERSION_H
#define HELIX_VERSION_H

#define HELIX_VERSION_MAJOR 4
#define HELIX_VERSION_MINOR 5
#define HELIX_VERSION_PATCH 0
#define HELIX_VERSION_STRING "4.5.0-alpha.1"

/* ABI compatibility integer: incremented on breaking changes to include/helix headers. */
#define HELIX_ABI_VERSION 1

#ifdef __cplusplus
extern "C" {
#endif

const char* helix_version_string(void);
int helix_abi_version(void);

#ifdef __cplusplus
}
#endif

#endif /* HELIX_VERSION_H */
