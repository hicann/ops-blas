# Security Statement

## Recommended Running User

For security considerations, it is not recommended to use administrator accounts such as root to run any command. Follow the principle of least privilege.

## File Permission Control

- It is recommended that you set the umask value of the running system to 0027 or higher on the host (including the host machine) and in the container, so that newly created folders have a default maximum permission of 750 and newly created files have a default maximum permission of 640.
- It is recommended that you take security measures such as permission control for sensitive content, including personal privacy data, commercial assets, source files, and various files saved during operator development. For example, for permission control over the installation directory of this project and the permission control over input public data files, refer to [A-Recommended maximum permissions for files (folders) in each scenario](#a-recommended-maximum-permissions-for-files-folders-in-each-scenario) for the configured permissions.
- During operator running, operator compilation files may be cached and stored in the `kernel_meta_*` folder in the running directory to speed up subsequent operator invocations. You can control the permissions of the generated files as needed.
- You need to properly control permissions during installation and usage. For the settings, refer to the file permission reference in [A-Recommended maximum permissions for files (folders) in each scenario](#a-recommended-maximum-permissions-for-files-folders-in-each-scenario).

## Build Security Statement

When you compile and install this project from the source code, you need to compile it by yourself. Some intermediate files are generated during compilation. It is recommended that you properly control the permissions of the intermediate files after compilation to ensure file security.

## Running Security Statement

- It is recommended that you write the operator invocation script based on the resource status of the running environment. If the operator invocation script does not match the resource status, for example, the space used for generating input data or golden model calculation results exceeds the memory capacity limit, or the data saved locally by the script exceeds the disk space, errors may occur and the process may exit unexpectedly.
- When an operator runs abnormally, it exits the process and prints error information. It is recommended that you locate the specific error cause based on the error message, including setting the operator to run synchronously and viewing log files.
- When an operator is invoked through [PyTorch](https://gitee.com/ascend/pytorch), running errors may occur due to version mismatch. For details, refer to the [PyTorch security statement](https://gitee.com/ascend/pytorch#%E5%AE%89%E5%85%A8%E5%A3%B0%E6%98%8E).

## Public Network Address Statement

The public network address statement in the code of this project is as follows:

|      Type      |                                           Open-source Code Address                                           |                            File Name                             |             Public IP Address/Public URL/Domain Name/Email Address/Compressed File Address             |                   Description                    |
| :------------: |:------------------------------------------------------------------------------------------:|:----------------------------------------------------------| :---------------------------------------------------------- |:-----------------------------------------|
|  Dependency  | N/A  | cmake/third_party/makeself-fetch.cmake | https://gitcode.com/cann-src-third-party/makeself/releases/download/release-2.5.0-patch1.0/makeself-release-2.5.0-patch1.tar.gz | Downloads the makeself source code from gitcode as a compilation dependency |
|  Dependency  | https://gitcode.com/cann/ops-tensor | cmake/third_party/ops-tensor.cmake | https://gitcode.com/cann/ops-tensor (git clone with fixed commit c1326e7a7fb30536dc3517ac40e06935aba5e88d, and run submodule update --init --recursive to pull the include/tensor_api submodule) | Clones the ops-tensor source code from gitcode and initializes the submodule as a compilation dependency |
|  Dependency  | https://gitcode.com/cann/catlass | cmake/third_party/gemmex-catlass.cmake | https://gitcode.com/cann/catlass (fixed commit 14d5536bb59cb5822ea3f3e2090b0917d7a4e7b4, and verify the hash of the include/ header file tree) | Compilation dependency of arch22 GemmEx; verified local source code can be used with offline mode enabled |
|  Dependency  | https://gitcode.com/google/googletest.git | install_deps.sh (install_googletest function) | https://gitcode.com/google/googletest.git (git clone --depth 1 --branch release-1.11.0, and compile and install the source code) | Clones the googletest release-1.11.0 source code from gitcode for compilation and installation as a test dependency |

---

## Vulnerability Handling Mechanism

[Vulnerability management](https://gitcode.com/cann/community/blob/master/security/security.md)

## Appendix

### A-Recommended maximum permissions for files (folders) in each scenario

| Type           | Maximum Linux Permission Reference |
| -------------- | ---------------  |
| User home directory                        |   750 (rwxr-x---)            |
| Program files (including script files and library files)       |   550 (r-xr-x---)             |
| Program file directory                      |   550 (r-xr-x---)            |
| Configuration file                          |  640 (rw-r-----)             |
| Configuration file directory                      |   750 (rwxr-x---)            |
| Log file (recording completed or archived)        |  440 (r--r-----)             |
| Log file (recording)                |    640 (rw-r-----)           |
| Log file directory                      |   750 (rwxr-x---)            |
| Debug file                         |  640 (rw-r-----)         |
| Debug file directory                     |   750 (rwxr-x---)  |
| Temporary file directory                      |   750 (rwxr-x---)   |
| Maintenance and upgrade file directory                  |   770 (rwxrwx---)    |
| Service data file                      |   640 (rw-r-----)    |
| Service data file directory                  |   750 (rwxr-x---)      |
| Directory of key components, private keys, certificates, and ciphertext files    |  700 (rwx------)     |
| Key components, private keys, certificates, and encrypted ciphertext        | 600 (rw-------)      |
| Encryption/decryption APIs and encryption/decryption scripts            |   500 (r-x------)        |
