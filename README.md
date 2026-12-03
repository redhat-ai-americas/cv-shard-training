# RarePlanes training

Fine-tune an aircraft classifier on OpenShift AI 3.5. A workbench starts one pipeline. That pipeline builds a balanced dataset from the public [RarePlanes](https://www.iqt.org/library/rareplanes-public-user-guide) synthetic images, fine-tunes ImageNet ResNet-50 on two GPUs, and writes the held-out scores to MLflow.

With the defaults, two L40S GPUs finish five epochs in about three minutes. Held-out accuracy is about 99% on 3,500 images. The mistakes that remain are mostly medium twin jets confused with large twin jets.

The seven classes are `small_single_prop`, `small_multi_prop`, `small_jet`, `medium_prop`, `medium_twin_jet`, `large_twin_jet`, and `large_quad_jet`. Each class is capped at 5,000 training crops and 500 held-out crops. Crops are 224×224.

RarePlanes is published by CosmiQ Works and AI.Reverie under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The images stay on the shared volume. They are not in git. Seven small crops used by the MCP image are the exception. They are in `mcp/samples/`.

## Quick start

You need `oc` logged into a cluster where an admin has already installed OpenShift AI 3.5, MLflow, a pipeline server, two GPU nodes, and the Trainer runtime named in [Prerequisites](#prerequisites). The values in this repo match one sandbox. On another cluster, change the settings in [Configuration](#configuration) before you apply anything.

1. Create the artifact secret in the project. Do not commit it.

   ```bash
   oc create secret generic aws-s3-pipelines \
     --from-literal=AWS_ACCESS_KEY_ID=YOUR_KEY \
     --from-literal=AWS_SECRET_ACCESS_KEY=YOUR_SECRET \
     -n cv-shard-training
   ```

2. Apply the manifests in this order.

   ```bash
   oc apply -f manifests/namespace.yaml
   oc apply -f manifests/pvc.yaml
   oc apply -f manifests/workbench.yaml
   oc apply -f manifests/workflow-controller-config.yaml
   oc apply -f manifests/dspa.yaml
   oc apply -f manifests/pipeline-rbac.yaml
   ```

3. Wait until the workbench and the pipeline server are ready. In the dashboard open the project, then **Manage pipeline server → Advanced settings**, and turn on **Allow pipeline tasks to log directly to MLflow**.
4. Open the workbench **CV shard training**. Clone this repo into `/opt/app-root/src`. The shared volume is `/opt/app-root/src/data` in the workbench and `/data` on the pipeline and training pods.
5. Run `demo.ipynb` from the top. The last cell copies the scripts to `/data/code`, installs the dataset reader on the shared volume, and starts the pipeline.

   From a workbench terminal, the same start is:

   ```bash
   mkdir -p /opt/app-root/src/data/code
   cp rareplanes_classes.py prepare_rareplanes.py train.py submit_trainjob.py gpu_sample.py torchrun.sh \
     /opt/app-root/src/data/code/
   pip install --index-url https://pypi.org/simple \
     --target /opt/app-root/src/data/pydeps --no-deps \
     webdataset==0.2.100 braceexpand
   python pipeline.py --epochs 5
   ```

6. Open **Develop and train → Pipelines**. The run is `rareplanes-classification`, version `v1`, with steps `prepare`, `train`, and `evaluate`. The first prepare downloads annotations and the source images it needs. Later runs with the same caps and seed reuse that work.
7. Open **Develop and train → Experiments (MLflow)** and the experiment `rareplanes-classification`. Read the nested train run and the nested evaluate run. The parent run stays empty.

## How it works

The workbench only starts the run. Prepare, training, and evaluation are the three pipeline steps.

```mermaid
flowchart LR
  wb[Workbench] --> pipe[Pipeline]
  s3["RarePlanes public S3"] --> prepare
  pipe --> prepare
  prepare --> data["Balanced 224px set"]
  prepare --> weights["ImageNet ResNet-50 weights"]
  data --> train[TrainJob]
  weights --> train
  train --> evaluate[Eval TrainJob]
  data --> evaluate
  train --> mlflow[MLflow]
  evaluate --> mlflow
```

`prepare` lists the synthetic training annotations, keeps boxes that match the seven classes, and downloads only the source images required to fill the caps. It crops in memory and does not store the source PNGs. Crops from one source image stay in the same split. The step also downloads the ImageNet ResNet-50 weights. A stamp at `/data/rareplanes/stamp.json` makes the next matching run skip that work. `/data/rareplanes/selection.json` skips the annotation listing only. The image download still runs until the stamp is written.

`train` submits a Kubeflow Trainer v2 TrainJob and waits. Two nodes, one GPU each, run `train.py`. The job loads the ImageNet weights, replaces the final layer with seven outputs, and fine-tunes. Rank 0 writes `/data/models/resnet50.pt` and the metrics JSON.

`evaluate` submits a second TrainJob that loads that checkpoint and scores the held-out crops.

The training pods do not call MLflow. They have the GPUs and no MLflow credentials. `gpu_sample.py` samples `nvidia-smi` on those pods. After the TrainJob finishes, the pipeline task logs the samples on the nested run under the `system/` names MLflow shows as System metrics.

Editing a script in the git checkout does not change a run. The pods execute the copies in `/data/code`. Copy the script again, or rerun the last notebook cell, before the next run.

## Prerequisites

OpenShift AI 3.5, with a cluster admin having already enabled:

- The MLflow operator and an `mlflow` custom resource. A small server uses SQLite and a volume for artifacts. [Install and configure MLflow](https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.5/html/working_with_mlflow/installing-mlflow_mlflow).
- Data science pipelines, so the project can own a pipeline server.
- A Kubeflow Trainer v2 cluster runtime named `torch-distributed-cuda130-torch211-py312`. [Run TrainJobs](https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.5/html/working_with_distributed_workloads/running-kubeflow-trainerv2_distributed-workloads).
- Two GPU nodes. The TrainJob asks for one GPU on each of two nodes.
- An RWX storage class for the shared data volume, and an RWO class for the workbench disk and the pipeline database. The manifests use `efs-csi` and `gp3-csi`.
- A hardware profile for the workbench. The manifest selects `large-cpu-profile` in `redhat-ods-applications`.
- An S3 bucket for pipeline artifacts, and keys you can put in a secret. The bucket is separate from the MLflow artifact store. It is also separate from the public RarePlanes bucket, which the prepare step reads anonymously.
- Egress from pipeline pods to `rareplanes-public` in `us-west-2` and to `download.pytorch.org`.

Training does not use MaaS or Kueue. The checkpoint stays on the shared volume. The chat models in [manifests/llm-deploy-models.yaml](manifests/llm-deploy-models.yaml) are separate GPU deployments, and they do use the MaaS gateway. Nothing in this repo installs OpenShift, the OpenShift AI operator, the MLflow operator, the GPU operator, a storage class, or a Trainer runtime.

## Configuration

Values in the repo match one sandbox. Change them before applying the manifests on another cluster. Names that include the project, such as the notebook base URL and `PIPELINE_HOST`, have to move together.

| Setting | Change it in | Sandbox value | On another cluster |
| --- | --- | --- | --- |
| Project | every manifest, and `pipeline.py` `NAMESPACE` | `cv-shard-training` | Your project name |
| Shared data volume | `manifests/pvc.yaml` `cv-data` | `efs-csi`, 100Gi, ReadWriteMany | Your RWX class. The prepared set is about 1GB |
| Workbench disk | `manifests/pvc.yaml` `cv-workbench` | `gp3-csi`, 20Gi | Your RWO class |
| Pipeline database | `manifests/dspa.yaml` | `gp3-csi`, 10Gi MariaDB | Your RWO class |
| S3 bucket, region, host | `manifests/dspa.yaml` and `manifests/workflow-controller-config.yaml` | `cv-shard-pipelines-9j696` in `us-east-2` | Your bucket. This is the pipeline artifact store |
| S3 keys | secret `aws-s3-pipelines` | not in git | `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` |
| Dashboard host | `pipeline.py` `DASHBOARD`, `manifests/workbench.yaml` `MLFLOW_TRACKING_URI` | `rh-ai.apps.ocp.9j696.sandbox5421.opentlc.com` | Your OpenShift AI route |
| Pipeline API | `pipeline.py` `PIPELINE_HOST` | `ds-pipeline-dspa.cv-shard-training.svc.cluster.local:8443` | Same service name in your project |
| Workbench image and size | `manifests/workbench.yaml` | PyTorch 3.5, 2 CPU, 8Gi | Keep a 3.5 image that includes PyTorch and MLflow |
| Trainer runtime | `submit_trainjob.py` `RUNTIME` | `torch-distributed-cuda130-torch211-py312` | A CUDA TrainJob runtime that exists on the cluster |
| GPUs | `submit_trainjob.py` `build_train_job` | 2 nodes, 1 GPU, 4 CPU, 24Gi each | Match the nodes you have |
| Pipeline task image | `pipeline.py` `BASE_IMAGE` | `s2i-generic-data-science-notebook:3.5` | The 3.5 data science notebook image |
| Pipeline version | `pipeline.py` `VERSION_NAME` | `v1` | A new name each time the graph changes. Versions are immutable |
| Classifier service | `manifests/rareplanes-inferenceservice.yaml` | `rareplanes-resnet50` in `cv-shard-training` | CPU only. onnx-1. No route and no token |
| MCP image and server | `scripts/build-mcp.sh`, `manifests/rareplanes-mcpserver.yaml` | `rareplanes-mcp:latest` | Rebuild after a class-map change, then delete the MCP pod |
| Chat models | `manifests/llm-deploy-models.yaml` | `gpt-oss-20b` and `ministral-3-14b` in `llm-deploy` | One L40S each. Change the node type and hardware profile on another cluster |
| Demo login | `manifests/ai-dev-rolebinding.yaml` | group `ai-dev` has `edit` on this project | The group has to exist. MaaS access is a separate subscription |

`pipeline.py` uses `verify_ssl=False` when it talks to the in-cluster pipeline API from the workbench. The workflow controller still needs the cluster CA, which is `SSL_CERT_FILE=/kfp/certs/ca.crt` in the workflow ConfigMap. Apply that ConfigMap before `dspa.yaml`. Leave the generated ConfigMap `ds-pipeline-workflow-controller-dspa` alone. The operator replaces it.

On a server that is already running, do not full-apply `dspa.yaml`. The file is the starting spec, and a live server may have gained fields since.

| Manifest | What it creates |
| --- | --- |
| `manifests/namespace.yaml` | Project `cv-shard-training`, visible on the dashboard |
| `manifests/pvc.yaml` | Workbench home volume and the shared data volume |
| `manifests/workbench.yaml` | Jupyter workbench on the PyTorch 3.5 image |
| `manifests/workflow-controller-config.yaml` | Pipeline artifact store and the CA the workflow controller trusts |
| `manifests/dspa.yaml` | Pipeline server: API, MariaDB, and the workflow controller |
| `manifests/pipeline-rbac.yaml` | Lets the workbench start runs, and lets the pipeline create TrainJobs |
| `manifests/rareplanes-servingruntime.yaml` | Project ServingRuntime copied from the OpenVINO template |
| `manifests/rareplanes-inferenceservice.yaml` | CPU ONNX inference service on `cv-data` |
| `manifests/rareplanes-mcpserver.yaml` | MCP server that calls the inference service |
| `manifests/llm-deploy-models.yaml` | Two single-GPU chat models and their MaaS model refs |
| `manifests/ai-dev-rolebinding.yaml` | Lets group `ai-dev` edit this project |

## Training defaults

| Knob | Default | Where |
| --- | --- | --- |
| Train crops per class | 5,000 | `pipeline.py --train-per-class` |
| Held-out crops per class | 500 | `pipeline.py --test-per-class` |
| Classes and image size | seven classes, 224×224 JPEG | `rareplanes_classes.py`, `prepare_rareplanes.py` |
| Split seed | 17 | `prepare_rareplanes.py --seed` |
| Epochs | 5 | `pipeline.py --epochs` |
| Batch, workers, learning rate | 128, 2 workers per GPU, SGD 0.01, momentum 0.9 | `train.py` |
| Model | ResNet-50, ImageNet-1K weights, new 7-way head | `train.py` |
| Normalization | ImageNet mean and std | `train.py` |
| Train wait | 3,600 seconds | `submit_trainjob.py` `TIMEOUT_SEC` |

Prepare stops if any class has fewer than 5,500 usable boxes. A box is usable when it stays off the image border and is at least 8 pixels on a side. Trijets, unpowered aircraft, and medium four-engine jets are excluded. The class rules are in `rareplanes_classes.py`.

The workbench image already has Python 3.12, PyTorch, Pillow, NumPy, matplotlib, and MLflow. The pipeline task image has MLflow and matplotlib. The Trainer image has CUDA, PyTorch, and `nvidia-smi`. This demo adds `kfp==2.17.0` on the workbench, and `webdataset==0.2.100` plus `braceexpand` under `/data/pydeps`. The TrainJob imports the dataset reader from `/data/pydeps`. It does not use the workbench site-packages.

## What a successful run shows

The train curve is the training set, one point per epoch. On the defaults it moves from about 88% in epoch 1 to about 98% in epoch 2, then gains a fraction of a point. The confusion matrix and the `test_*` scores are the held-out 500 crops per class. Matrix rows are the true class and columns are the predicted class, in the class order above.

The top-level `loss`, `train_accuracy`, `images`, and `steps` in `train-metrics.json` describe the last epoch. `train_seconds` and `images_per_sec` cover the whole fit. History for every epoch is in `history`.

| Step | Metrics |
| --- | --- |
| `prepare` | `train_count`, `test_count`, `image_count`, and `train_<class>` / `test_<class>` |
| `train` | `loss`, `train_accuracy`, macro and per-class precision, recall, and F1, once per epoch. `images_per_sec` covers the whole fit. System metrics: `system/node_<n>/gpu_<i>_utilization_percentage` and `system/node_<n>/gpu_<i>_memory_usage_megabytes` |
| `evaluate` | `test_loss`, `test_accuracy`, `test_images`, macro and weighted precision, recall, and F1, per-class scores and support, and one `test_cm_<true>_<predicted>` count per cell. Also `confusion_matrix.png`, `.json`, and `.txt` |

The platform copies ordinary `metrics.log_metric` scalars even when the MLflow checkbox is off. The epoch curve, the matrix image, and the GPU series need the checkbox. The task logs into the run the driver already created. It does not call `mlflow.start_run()`.

GPU samples arrive every 15 seconds. An eval job shorter than that interval often keeps only the startup sample. A missing `nvidia-smi`, or a failed write of the GPU series or the matrix image, is printed and does not fail the step.

| Path | Contents |
| --- | --- |
| `/data/rareplanes/selection.json` | Chosen boxes. A rerun can skip the annotation listing when this file matches |
| `/data/rareplanes/stamp.json` | Written after a finished prepare. The next matching run returns immediately |
| `/data/rareplanes/preview.jpg` | Four example crops from each class |
| `/data/shards/train`, `/data/shards/test` | Prepared train and held-out sets, plus `manifest.json` |
| `/data/metrics/train-metrics.json` | Epoch history, confusion counts, images per second |
| `/data/metrics/test-metrics.json` | Held-out scores and the confusion matrix |
| `/data/models/resnet50-imagenet.pth` | ImageNet ResNet-50 weights |
| `/data/models/resnet50.pt` | Fine-tuned checkpoint written by rank 0 |
| `/data/models/rareplanes-resnet50/1/model.onnx` | ONNX file served by OpenVINO. The checkpoint is unchanged |
| `/data/models/rareplanes-samples/` | One labeled crop per class, used to check the served model |
| `/data/code` | The copies of the scripts the pods execute |
| `/data/pydeps` | Dataset reader used by the TrainJob |

Paths above are what the pipeline and the TrainJobs see. In the workbench, prefix them with `/opt/app-root/src`.

## Serve the model

The served model is ONNX on CPU, not the training checkpoint. In the workbench, from this repo:

```bash
python export_onnx.py
```

That reads `/opt/app-root/src/data/models/resnet50.pt` and writes the OpenVINO layout under `data/models/rareplanes-resnet50/`. In the dashboard the deployment is a predictive model, framework **onnx-1**, runtime OpenVINO Model Server, hardware profile `default-profile` (2 CPU, 4Gi). It has no external route and no token authentication.

The manifests that match the running objects are [manifests/rareplanes-servingruntime.yaml](manifests/rareplanes-servingruntime.yaml) and [manifests/rareplanes-inferenceservice.yaml](manifests/rareplanes-inferenceservice.yaml). The runtime template lists a GPU as recommended. This deployment does not request one.

The in-cluster address is `http://rareplanes-resnet50-predictor.cv-shard-training.svc.cluster.local`. A check from the workbench posts the seven sample crops:

```bash
python export_onnx.py --check \
  http://rareplanes-resnet50-predictor.cv-shard-training.svc.cluster.local/v2/models/rareplanes-resnet50/infer
```

Request count, response time, CPU, and memory are on the project **Deployments** tab, **Endpoint performance**.

A later training run does not refresh the ONNX file. Run `export_onnx.py` again, then roll the predictor. OpenVINO is not polling the volume for a new file.

## MCP tool

The classifier is an MCP server so a later UI can pass photo bytes into a tool. The Gen AI Playground is not wired to it. The playground image control does not fill an arbitrary tool argument.

The server is stateless. One call returns the class, the confidence, the wingspan and propulsion attributes, and the dataset makes that fall in that class. A batch of up to eight images also returns a tally for that call only. A running total across uploads belongs in the UI session.

| Tool | What it does |
| --- | --- |
| `describe_aircraft_classes` | The seven classes, their attributes, the makes in each class, and the excluded makes |
| `classify_overhead_aircraft` | One crop. The argument is an http(s) URL, `sample:<class>`, a data URL, or `base64:<jpeg>` |
| `classify_aircraft_batch` | Up to eight of those inputs, plus a tally |

Class facts live only in `rareplanes_classes.py`. The image build copies that file into `mcp/` and deletes the copy afterward. `scripts/build-mcp.sh` does that, creates the binary Docker build the first time, and deletes the running MCP pod so `imagePullPolicy: Always` loads the new image. A rollout restart does not replace this operator-owned pod.

The MCP Lifecycle Operator and the dashboard flag `mcpCatalog: true` have to be on before `manifests/rareplanes-mcpserver.yaml` will apply. The custom server shows on the project **Deployments** tab. It is not one of the catalog cards. Its address on this sandbox is `http://rareplanes-mcp.cv-shard-training.svc.cluster.local:8080/mcp`.

DNS rebinding protection is off in `mcp/server.py`. The pod is called by a cluster DNS name, and the default protection answers those requests with HTTP 421.

## Chat models

`manifests/llm-deploy-models.yaml` is the record of the two models deployed for the agent. Each one asks for one GPU.

| Name | Catalog model | Why this one |
| --- | --- | --- |
| `gpt-oss-20b` | `RedHatAI/gpt-oss-20b-essential` | Smaller tool-calling model. vLLM needs `--tool-call-parser openai` |
| `ministral-3-14b` | `RedHatAI/Ministral-3-14B-Instruct-2512` | Larger tool-calling model, FP8, one L40S. Parser `mistral` |

Both set `--enable-auto-tool-choice` and `--max-model-len 8192`. The node selector `g6e.2xlarge` and the hardware profile resource version match this sandbox. Change both before applying the file on another cluster.

The file also contains the `MaaSModelRef` objects that publish the models to MaaS. On this sandbox those refs are not applied yet, and the existing subscriptions still name the deleted models. Apply the refs only after each `LLMInferenceService` is Ready, then edit the subscriptions and the matching authorization policies together. A subscription without a policy returns 403. A policy without a subscription returns 429.

`manifests/ai-dev-rolebinding.yaml` lets group `ai-dev` open this project. That is project RBAC. It does not grant a MaaS token quota.

## What is left

The classifier, the MCP server, and both chat models are running on this sandbox. The agent UI is not, and a MaaS call from group `ai-dev` will fail until the subscriptions move to the new models.

1. Apply the two `MaaSModelRef` objects. Edit `ai-dev-sub` and `admin-maas-sub` so they include `gpt-oss-20b` and `ministral-3-14b`. Leave `ds-team-sub` on `gpt-oss-20b` only. Update the matching authorization policies to the same groups and models. Each model needs a token limit.
2. Log in as a member of `ai-dev`, create a MaaS API key, and send one chat completion that includes a tool definition. Confirm the call on the observability dashboard. A key created as `admin` is counted on the admin subscription.
3. Build the upload UI in this project. It takes one or more crops and a question, calls the MaaS model with these MCP tools declared, and runs `classify_aircraft_batch` itself when the model asks for a classification. The UI adds each returned tally into a session total. The model writes the answer from the tool JSON. The playground stays unwired.

## Repository layout

| Path | Purpose |
| --- | --- |
| `demo.ipynb` | Show a preview when one exists, copy the scripts, and start the pipeline |
| `rareplanes_classes.py` | Make-to-class map, the attributes returned by the MCP tools, and the border filter |
| `prepare_rareplanes.py` | Download, balance, crop, and write the prepared set |
| `train.py` | Fine-tune or evaluate ResNet-50 |
| `export_onnx.py` | Export the checkpoint to ONNX and check the served model |
| `submit_trainjob.py` | Create a TrainJob, wait, and log GPU samples |
| `gpu_sample.py` | Sample `nvidia-smi` until the training pod exits |
| `torchrun.sh` | Start `train.py` with the Trainer runtime's `PET_*` environment |
| `pipeline.py` | Register the pipeline, if needed, and start a run |
| `tests/test_handoff.py` | Class map, border filter, stamp skip, and metric-name checks. No cluster and no GPU |
| `tests/test_export.py` | ONNX output paths. No cluster and no PyTorch |
| `mcp/` | MCP server image. `rareplanes_classes.py` is copied here only for a build |
| `scripts/build-mcp.sh` | Copy the class map, build the image, and recycle the MCP pod |
| `manifests/` | Project, volumes, workbench, pipeline server, TrainJob RBAC, the model server, the MCP server, and the chat models |

```bash
python -m unittest tests.test_handoff tests.test_export
```

## Changing the pipeline

Pipeline version `v1` is the graph in this repo. A change to the component code in `pipeline.py` needs a new `VERSION_NAME`, because the server will not replace a version. A change only to the scripts on the volume does not.

Compare runs in **Develop and train → Experiments (MLflow)**. The dashboard view is read-only. [Track and compare experiments](https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.5/html/working_with_mlflow/track-and-compare-mlflow-experiments_mlflow).
