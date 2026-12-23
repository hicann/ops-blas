# Environment Deployment

Before learning the QuickStart or the operations of various tutorials, please first complete the basic environment setup by referring to the following steps, ensuring that the NPU driver, firmware, and CANN software (`Ascend-cann-toolkit` and `Ascend-cann-ops`) have been installed.

## Environment Installation

This project provides multiple ways to set up the Ascend environment. Choose as needed.

> **Note**: The meanings of compilation mode and running mode mentioned in this document are as follows. Choose according to the actual situation.
>
> - Compilation mode: for the scenario of only compiling this project without running it, you only need to install the CANN toolkit package.
> - Running mode: for the scenario of running this project (compilation-and-running or pure running), you need to install the driver and firmware, the CANN toolkit package, and the CANN ops package.

|  Installation Method  |  Usage Description  |  Usage Scenario  |
| ----- | ------ | ------ |
|  CANNLab  | One-stop development platform, providing an online, directly runnable Ascend environment without manual installation.<br>Currently providing single-machine compute power, **with the latest commercial CANN package installed by default**. | For developers without Ascend devices.|
|  Docker  | The Docker image is an efficient deployment method, with the CANN package and required dependencies pre-integrated.<br>Currently applicable only to the Atlas A2 series products, and the OS supports only Ubuntu. **The latest commercial CANN package is installed by default**. |For developers with Ascend devices who need to quickly set up an environment.|
|  Manual installation  | Manually installs the CANN package and basic dependencies, with high flexibility. |For developers with Ascend devices who want to experience manual CANN package installation or the latest master branch capabilities.|

### Method 1: CANNLab

For developers without Ascend devices, you can directly use the CANNLab cloud development environment, that is, the "**one-stop development platform**". This platform provides you with an online, directly runnable Ascend environment, in which the required driver firmware, software packages, and dependencies have been installed, requiring no manual installation.

> **Note**: The environment installs the latest commercial CANN package by default, so take care to match it with the software when downloading source code. For more information about the development platform, see the [CANNLab guide](https://gitcode.com/org/cann/discussions/54).

1. Enter the open-source project and click the "`CANNLab`" button to log in with a certified Huawei Cloud account. If you have not registered or been certified, register and get certified according to the page prompts.

   <img src="../../zh/figures/cloudIDE.png" alt="Cloud platform"  width="750px" height="85px">

2. Create an NPU environment and configure the specifications according to the page prompts. After starting the cloud development environment, click "`Connect > WebIDE`" to enter the one-stop development platform.

   The resources of the current open-source project are by default in the `/mnt/workspace/gitCode/${gitCode_id}` directory, where \$\{gitCode\_id\} denotes the developer's personal gitCode account.

   <img src="../../zh/figures/webIDE.png" alt="Cloud platform"  width="1000px" height="150px">

### Method 2: Docker Deployment

For developers with Ascend devices who want to quickly set up the Ascend environment, you can deploy with a Docker image.

> **Note**:
>
> - The image file is relatively large and takes some time to download; please wait patiently. The options of docker commands can be queried through `docker --help`.
> - The environment installs the latest commercial CANN package by default, so take care to match it with the software when downloading source code.

1.**Install the driver and firmware (running-mode dependency)**

For the download and installation of the Ascend driver and firmware on the host machine, see the "Prepare Software Packages" and "Install NPU Driver and Firmware" chapters in the [CANN Software Installation Guide](https://www.hiascend.com/document/redirect/CannCommunityInstWizard). The driver and firmware are running-mode dependencies; if you are only compiling operators, they do not need to be installed.

2.**Download the image**

- Step 1: Log in to the host machine as the root user. Ensure that the host machine has the Docker engine installed (version 1.11.2 or later).
- Step 2: Pull the image with the CANN software package and the dependencies required by `ops-blas` pre-integrated from the [Ascend image repository](https://www.hiascend.com/developer/ascendhub/detail/17da20d1c2b6493cb38765adeba85884). The commands are as follows; choose according to the actual architecture:

    ```bash
    # Example: pull the CANN development image of the ARM architecture
    docker pull --platform=arm64 swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.0.0-910b-ubuntu22.04-py3.10-ops
    # Example: pull the CANN development image of the X86 architecture
    docker pull --platform=amd64 swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.0.0-910b-ubuntu22.04-py3.10-ops
    ```

3.**Run Docker**

After pulling the image, start the container with specific parameters so that the container can access the Ascend devices of the host.

```bash
docker run --name cann_container --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc -v /usr/local/dcmi:/usr/local/dcmi -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info -v /etc/ascend_install.info:/etc/ascend_install.info -it swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.0.0-910b-ubuntu22.04-py3.10-ops bash
```

| Parameter | Description | Notes |
| :--- | :--- | :--- |
| `--name cann_container` | Specifies a name for the container for easy management. | Customizable. |
| `--device /dev/davinci0` | Core: maps the NPU device card of the host machine into the container, and multiple NPU device cards can be mapped. | Must be adjusted according to the actual situation: `davinci0` corresponds to the 0th NPU card in the system. First execute the `npu-smi info` command on the host machine, and modify this number according to the device numbers shown in the output (such as `NPU 0`, `NPU 1`).|
| `--device /dev/davinci_manager` | Maps the NPU device management interface. | - |
| `--device /dev/devmm_svm` | Maps the device memory management interface. | - |
| `--device /dev/hisi_hdc` | Maps the communication interface between the host and the device. | - |
| `-v /usr/local/dcmi:/usr/local/dcmi` | Mounts the tools and libraries related to the device container management interface (DCMI). | - |
| `-v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi` | Mounts the `npu-smi` tool. | Allows this command to be run directly in the container to query NPU status and performance information.|
| `-v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/` | Key mount: maps the NPU driver library of the host machine into the container. | - |
| `-v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info` | Mounts the driver version information file. | - |
| `-v /etc/ascend_install.info:/etc/ascend_install.info` | Mounts the CANN software installation information file. | - |
| `-it` | Combined parameter of `-i` (interactive) and `-t` (allocating a pseudo-terminal). | - |
| `swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.0.0-910b-ubuntu22.04-py3.10-ops` | Specifies the Docker image to run. |Ensure that this image name and tag are exactly consistent with the image pulled through `docker pull`. |
| `bash` | Command executed immediately after the container starts. | - |

### Method 3: Manual Installation

For developers with Ascend devices who want to manually set up the Ascend environment, please refer to the following steps.

#### Install Software

- **Scenario 1: Experience the latest master capabilities or develop based on the CANN weekly version**

    1. **Install the driver and firmware (running-mode dependency)**

        For the download and installation operations, see the "Prepare Software Packages" and "Install NPU Driver and Firmware" chapters in the [CANN Software Installation Guide](https://www.hiascend.com/document/redirect/CannCommunityInstWizard). The driver and firmware are running-mode dependencies; if you are only compiling operators, they do not need to be installed.

    2. **Install the CANN package**

        See [CANN Quick Installation](https://www.hiascend.com/cann/download), select the `Weekly version`, download the corresponding package according to the product series, CPU architecture, and operating system, and finally complete the installation by referring to the command provided on the page.

- **Scenario 2: Experience branch capabilities or develop based on the CANN stable version**

    See [CANN Quick Installation](https://www.hiascend.com/cann/download), select the `stable version` (supporting only CANN 9.0.0 and later), download the corresponding package according to the product series, CPU architecture, and operating system, and finally complete the installation by referring to the command provided on the page.

> Note: If the commands provided on the CANN Quick Installation page execute the `.run` package starting with `./`, first execute `chmod +x` on the downloaded `.run` package to grant it executable permission.

#### Install Basic Dependencies

The basic dependencies of this project are as follows. Take care to satisfy the version requirements.

- python >= 3.7.0 (recommended version <= 3.10)
- gcc >= 7.3.0
- cmake >= 3.20.0
- gawk (the first mandatory dependency of install_deps.sh; the installation script aborts when it is missing)
- pigz (optional; improves the packaging speed after installation; recommended version >= 2.4)
- dos2unix
- make
- patch
- googletest (a dependency only when executing ST; recommended version [release-1.11.0](https://gitcode.com/google/googletest))
- libblas-dev, liblapack-dev (dependencies only when executing ST, used for golden reference computation)

The preceding dependencies can be installed with one click through the project script. The operation steps are as follows:

1. Download the source code.

    Download the source code of the branch matching the CANN version. The command is as follows, with \$\{tag\_version\} replaced by the branch tag name.

    ```bash
    git clone -b ${tag_version} https://gitcode.com/cann/ops-blas.git
    cd ops-blas
    ```

2. Install the dependencies.

    First install the preceding dependencies with one click through install\_deps.sh in the project root directory. The command is as follows. If you encounter an unsupported system, refer to that file to adapt it yourself.

    ```bash
    bash install_deps.sh
    ```

    After installation, continue installing the Python third-party library dependencies through requirements.txt in the project root directory. The command is as follows.

    ```bash
    pip3 install -r requirements.txt
    ```

## Environment Verification

After installing the CANN package, you need to verify whether the environment and driver are normal.

- **Check the NPU device**

    ```bash
    # Run npu-smi; if the device information is displayed normally, the driver is normal
    npu-smi info
    ```

- **Check the CANN version**

    ```bash
    # View the CANN toolkit package version information (installed at the default path); replace /usr/local with /home/developer in the CANNLab scenario
    cat /usr/local/Ascend/cann/${arch}-linux/ascend_toolkit_install.info
    # View the CANN ops package version information (installed at the default path); replace /usr/local with /home/developer in the CANNLab scenario
    cat /usr/local/Ascend/cann/${arch}-linux/ascend_ops_install.info
    ```

## Environment Variable Configuration

Choose an appropriate command as needed to make the environment variables take effect.

```bash
# Installed at the default path, taking the root user as an example (for non-root users, replace /usr/local with ${HOME})
source /usr/local/Ascend/cann/set_env.sh
# Installed at a specified path
# source ${install_path}/cann/set_env.sh
```
