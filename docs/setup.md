# Setup

Steps to stand this demo up on OpenShift AI 3.5. [README.md](../README.md) explains what each piece does. Change the project name, hosts, and storage classes in the [configuration table](../README.md#configuration) before applying the manifests on another cluster.

## Before you start

Nothing in this repo installs the platform. These have to be in place already:

- OpenShift AI 3.5, with MLflow and data science pipelines.
- A Kubeflow Trainer v2 runtime named `torch-distributed-cuda130-torch211-py312`, and GPU nodes for the TrainJob. The default job asks for one GPU on each of two nodes.
- An RWX storage class for the shared data volume and an RWO class for the workbench disk and the pipeline database.
- An S3 bucket for pipeline artifacts, separate from the public RarePlanes bucket and from the MLflow artifact store.
- Egress to `rareplanes-public` in `us-west-2` and to `download.pytorch.org`.
- Model as a service, if you will call a chat model from the upload UI later.

## 1. Project and training

Create the artifact secret in the project. Do not commit it.

```bash
oc create secret generic aws-s3-pipelines \
  --from-literal=AWS_ACCESS_KEY_ID=YOUR_KEY \
  --from-literal=AWS_SECRET_ACCESS_KEY=YOUR_SECRET \
  -n cv-shard-training
```

Apply the project, the volumes, the workbench, and the pipeline server. Apply the workflow ConfigMap before `dspa.yaml`. On a pipeline server that is already running, do not full-apply `dspa.yaml` again.

```bash
oc apply -f manifests/namespace.yaml
oc apply -f manifests/pvc.yaml
oc apply -f manifests/workbench.yaml
oc apply -f manifests/workflow-controller-config.yaml
oc apply -f manifests/dspa.yaml
oc apply -f manifests/pipeline-rbac.yaml
```

In the dashboard open the project, then **Manage pipeline server → Advanced settings**, and turn on **Allow pipeline tasks to log directly to MLflow**.

Open the workbench, clone this repo into `/opt/app-root/src`, and run `demo.ipynb` from the top. The same terminal commands are in the README quick start. The pods execute the copies under `/data/code`. Copy the scripts again before the next run.

## 2. Serve the classifier

Training writes `/data/models/resnet50.pt`. Serving uses an ONNX copy and leaves that checkpoint as it is. In the workbench:

```bash
python export_onnx.py
oc apply -f manifests/rareplanes-servingruntime.yaml
oc apply -f manifests/rareplanes-inferenceservice.yaml
```

The deployment is a predictive model, framework **onnx-1**, on CPU, with no external route and no token. The storage URI is `pvc://cv-data/models/rareplanes-resnet50`, because OpenVINO reads `<dir>/1/model.onnx`.

Check from the workbench:

```bash
python export_onnx.py --check \
  http://rareplanes-resnet50-predictor.cv-shard-training.svc.cluster.local/v2/models/rareplanes-resnet50/infer
```

A later training run does not refresh the ONNX file. Export again, then roll the predictor.

## 3. MCP server

Turn on the MCP Lifecycle Operator, then the MCP page in the dashboard:

```bash
oc patch datasciencecluster default-dsc --type merge -p '{"spec":{"components":{"mcplifecycleoperator":{"managementState":"Managed"}}}}'
oc patch odhdashboardconfig odh-dashboard-config -n redhat-ods-applications --type merge -p '{"spec":{"dashboardConfig":{"mcpCatalog":true}}}'
```

Wait until `MCPLifecycleOperatorReady` is True. Build the image and apply the server:

```bash
bash scripts/build-mcp.sh
oc apply -f manifests/rareplanes-mcpserver.yaml
```

The build script copies `rareplanes_classes.py` into `mcp/` and deletes that copy afterward. Do not commit the copy. The server shows on the project **Deployments** tab. It is not a catalog card. Its address in this project is `http://rareplanes-mcp.cv-shard-training.svc.cluster.local:8080/mcp`.

`imagePullPolicy` is `Always`. Deleting the pod loads a new image. A rollout restart does not replace this pod. When the new pod is Running:

```bash
oc exec -n cv-shard-training deploy/rareplanes-mcp -c mcp-server -- python check_tool.py
```

## 4. Chat model

This repo does not deploy a chat model, and it does not grant access to one. To finish the demo:

1. Deploy a tool-calling model from the model catalog and publish it as a MaaS endpoint.
2. Give callers access to that endpoint.
3. Point the upload UI at the endpoint. The UI sends photo bytes to `classify_aircraft_batch` and passes the tool JSON to the model. The model writes the answer. It is not the counter of record.

## 5. Upload UI

Still to build. It takes one or more crops and a question, calls the MaaS model with the three MCP tools declared, and runs `classify_aircraft_batch` when the model asks for a classification. Each call returns a tally for that batch only. The UI adds those tallies into a session total.

## Checks

```bash
oc get inferenceservice,mcpserver -n cv-shard-training
python -m unittest tests.test_handoff tests.test_export
```

The inference service and the MCP server should be Ready. The unit tests need no cluster and no GPU.
