# AWS Setup Guide for Distributed LLM Training

This guide provides step-by-step instructions for setting up AWS infrastructure to run the hybrid parallelism training pipeline.

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Instance Selection](#instance-selection)
3. [AWS Account Setup](#aws-account-setup)
4. [Single-Node Setup](#single-node-setup)
5. [Multi-Node Cluster Setup](#multi-node-cluster-setup)
6. [EFA Networking](#efa-networking)
7. [Storage Configuration](#storage-configuration)
8. [Running Training](#running-training)
9. [Cost Optimization](#cost-optimization)
10. [Troubleshooting](#troubleshooting)

---

## Prerequisites

Before starting, ensure you have:

- [ ] AWS Account with appropriate permissions
- [ ] AWS CLI installed and configured (`aws configure`)
- [ ] SSH key pair for EC2 access
- [ ] Basic familiarity with EC2, VPC, and IAM

### Install AWS CLI

```bash
# macOS
brew install awscli

# Linux
curl "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o "awscliv2.zip"
unzip awscliv2.zip
sudo ./aws/install

# Configure
aws configure
# Enter: AWS Access Key ID, Secret Access Key, Region (us-east-1 recommended)
```

---

## Instance Selection

### Recommended Instances for LLM Training

| Instance | GPUs | GPU Type | GPU Memory | vCPUs | RAM | Network | EFA | Spot Price* |
|----------|------|----------|------------|-------|-----|---------|-----|-------------|
| g5.xlarge | 1 | A10G | 24 GB | 4 | 16 GB | 10 Gbps | No | ~$0.30/hr |
| g5.2xlarge | 1 | A10G | 24 GB | 8 | 32 GB | 10 Gbps | No | ~$0.36/hr |
| g5.12xlarge | 4 | A10G | 96 GB | 48 | 192 GB | 40 Gbps | No | ~$1.70/hr |
| g5.48xlarge | 8 | A10G | 192 GB | 192 | 768 GB | 100 Gbps | Yes | ~$4.89/hr |
| p3.2xlarge | 1 | V100 | 16 GB | 8 | 61 GB | 10 Gbps | No | ~$0.92/hr |
| p3.8xlarge | 4 | V100 | 64 GB | 32 | 244 GB | 10 Gbps | No | ~$3.67/hr |
| p3.16xlarge | 8 | V100 | 128 GB | 64 | 488 GB | 25 Gbps | Yes | ~$7.34/hr |
| p4d.24xlarge | 8 | A100 | 320 GB | 96 | 1152 GB | 400 Gbps | Yes | ~$9.83/hr |
| p5.48xlarge | 8 | H100 | 640 GB | 192 | 2048 GB | 3200 Gbps | Yes | ~$25/hr |

*Spot prices vary by region and availability. On-demand is ~3x higher.

### Choosing the Right Instance

```
Development/Testing:
├── Budget-friendly: g5.xlarge ($0.30/hr spot)
├── Better performance: p3.2xlarge ($0.92/hr spot)
└── Multi-GPU testing: g5.12xlarge ($1.70/hr spot)

Production Training:
├── Cost-effective: p3.16xlarge ($7.34/hr spot)
├── High performance: p4d.24xlarge ($9.83/hr spot)
└── Maximum speed: p5.48xlarge ($25/hr spot)
```

---

## AWS Account Setup

### Step 1: Create IAM Role for EC2

```bash
# Create trust policy file
cat > ec2-trust-policy.json << 'EOF'
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Principal": {
        "Service": "ec2.amazonaws.com"
      },
      "Action": "sts:AssumeRole"
    }
  ]
}
EOF

# Create the role
aws iam create-role \
    --role-name LLMTrainingRole \
    --assume-role-policy-document file://ec2-trust-policy.json

# Attach policies for S3 access (for checkpoints)
aws iam attach-role-policy \
    --role-name LLMTrainingRole \
    --policy-arn arn:aws:iam::aws:policy/AmazonS3FullAccess

# Attach CloudWatch for logging
aws iam attach-role-policy \
    --role-name LLMTrainingRole \
    --policy-arn arn:aws:iam::aws:policy/CloudWatchLogsFullAccess

# Create instance profile
aws iam create-instance-profile --instance-profile-name LLMTrainingProfile
aws iam add-role-to-instance-profile \
    --instance-profile-name LLMTrainingProfile \
    --role-name LLMTrainingRole
```

### Step 2: Create Key Pair

```bash
# Create key pair
aws ec2 create-key-pair \
    --key-name llm-training-key \
    --query 'KeyMaterial' \
    --output text > ~/.ssh/llm-training-key.pem

# Set permissions
chmod 400 ~/.ssh/llm-training-key.pem
```

### Step 3: Create Security Group

```bash
# Get default VPC ID
VPC_ID=$(aws ec2 describe-vpcs --filters "Name=isDefault,Values=true" --query "Vpcs[0].VpcId" --output text)

# Create security group
SG_ID=$(aws ec2 create-security-group \
    --group-name llm-training-sg \
    --description "Security group for LLM distributed training" \
    --vpc-id $VPC_ID \
    --query 'GroupId' \
    --output text)

echo "Security Group ID: $SG_ID"

# Allow SSH (port 22)
aws ec2 authorize-security-group-ingress \
    --group-id $SG_ID \
    --protocol tcp \
    --port 22 \
    --cidr 0.0.0.0/0

# Allow PyTorch distributed (ports 29400-29500)
aws ec2 authorize-security-group-ingress \
    --group-id $SG_ID \
    --protocol tcp \
    --port 29400-29500 \
    --source-group $SG_ID

# Allow NCCL communication (all ports within security group)
aws ec2 authorize-security-group-ingress \
    --group-id $SG_ID \
    --protocol tcp \
    --port 0-65535 \
    --source-group $SG_ID

# Allow UDP for NCCL
aws ec2 authorize-security-group-ingress \
    --group-id $SG_ID \
    --protocol udp \
    --port 0-65535 \
    --source-group $SG_ID
```

### Step 4: Create S3 Bucket for Checkpoints

```bash
# Create bucket (use unique name)
BUCKET_NAME="llm-training-checkpoints-$(date +%s)"
aws s3 mb s3://$BUCKET_NAME --region us-east-1

echo "Bucket created: $BUCKET_NAME"

# Enable versioning (for checkpoint safety)
aws s3api put-bucket-versioning \
    --bucket $BUCKET_NAME \
    --versioning-configuration Status=Enabled
```

---

## Single-Node Setup

### Step 1: Find the Latest Deep Learning AMI

```bash
# Find latest PyTorch Deep Learning AMI
AMI_ID=$(aws ec2 describe-images \
    --owners amazon \
    --filters "Name=name,Values=Deep Learning AMI GPU PyTorch*Ubuntu*" \
    --query 'sort_by(Images, &CreationDate)[-1].ImageId' \
    --output text)

echo "AMI ID: $AMI_ID"
```

### Step 2: Launch Instance

```bash
# Launch a g5.xlarge for development
INSTANCE_ID=$(aws ec2 run-instances \
    --image-id $AMI_ID \
    --instance-type g5.xlarge \
    --key-name llm-training-key \
    --security-group-ids $SG_ID \
    --iam-instance-profile Name=LLMTrainingProfile \
    --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":200,"VolumeType":"gp3"}}]' \
    --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=llm-training-dev}]' \
    --query 'Instances[0].InstanceId' \
    --output text)

echo "Instance ID: $INSTANCE_ID"

# Wait for instance to be running
aws ec2 wait instance-running --instance-ids $INSTANCE_ID

# Get public IP
PUBLIC_IP=$(aws ec2 describe-instances \
    --instance-ids $INSTANCE_ID \
    --query 'Reservations[0].Instances[0].PublicIpAddress' \
    --output text)

echo "Public IP: $PUBLIC_IP"
```

### Step 3: Connect and Setup

```bash
# SSH into instance
ssh -i ~/.ssh/llm-training-key.pem ubuntu@$PUBLIC_IP
```

Once connected, run the setup script:

```bash
#!/bin/bash
# setup_instance.sh

set -ex

# Update system
sudo apt-get update
sudo apt-get upgrade -y

# Verify CUDA
nvidia-smi

# Activate PyTorch environment (Deep Learning AMI)
source activate pytorch

# Clone the training code
git clone https://github.com/YOUR_REPO/distributed_training_llm.git
cd distributed_training_llm

# Install dependencies
pip install -r requirements.txt

# Verify installation
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPUs: {torch.cuda.device_count()}')"
```

### Step 4: Run Training

```bash
# Single GPU
python hybrid_parallelism/train.py --config configs/dev_4gpu.yaml --dp 1 --tp 1 --pp 1

# Multi-GPU on single node
torchrun --nproc_per_node=4 hybrid_parallelism/train.py --config configs/dev_4gpu.yaml
```

---

## Multi-Node Cluster Setup

### Option A: Manual Multi-Node Setup

#### Step 1: Launch Multiple Instances

```bash
# Launch 4 p3.2xlarge instances
for i in {0..3}; do
    INSTANCE_ID=$(aws ec2 run-instances \
        --image-id $AMI_ID \
        --instance-type p3.2xlarge \
        --key-name llm-training-key \
        --security-group-ids $SG_ID \
        --iam-instance-profile Name=LLMTrainingProfile \
        --placement "GroupName=llm-cluster" \
        --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":200,"VolumeType":"gp3"}}]' \
        --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=llm-node-$i}]" \
        --query 'Instances[0].InstanceId' \
        --output text)

    echo "Node $i: $INSTANCE_ID"
done
```

#### Step 2: Create Placement Group (for better networking)

```bash
# Create placement group for low-latency networking
aws ec2 create-placement-group \
    --group-name llm-cluster \
    --strategy cluster
```

#### Step 3: Get Node IPs

```bash
# Get all node IPs
aws ec2 describe-instances \
    --filters "Name=tag:Name,Values=llm-node-*" "Name=instance-state-name,Values=running" \
    --query 'Reservations[].Instances[].[Tags[?Key==`Name`].Value|[0],PrivateIpAddress,PublicIpAddress]' \
    --output table
```

#### Step 4: Setup Each Node

Create a hosts file on each node:

```bash
# /etc/hosts or ~/.hosts
# Add on each node:
10.0.1.10  node0  # Master node
10.0.1.11  node1
10.0.1.12  node2
10.0.1.13  node3
```

Setup SSH between nodes (from master):

```bash
# Generate SSH key on master
ssh-keygen -t rsa -N "" -f ~/.ssh/id_rsa

# Copy to all nodes
for node in node1 node2 node3; do
    ssh-copy-id -i ~/.ssh/id_rsa.pub ubuntu@$node
done
```

#### Step 5: Run Distributed Training

On **each node**, run the appropriate command:

```bash
# Set environment variables
export MASTER_ADDR=10.0.1.10  # Master node private IP
export MASTER_PORT=29500
export WORLD_SIZE=4           # Total number of nodes
export NODE_RANK=0            # 0 for master, 1,2,3 for workers

# Run training
torchrun \
    --nnodes=$WORLD_SIZE \
    --nproc_per_node=1 \
    --node_rank=$NODE_RANK \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    hybrid_parallelism/train.py --config configs/hybrid_8gpu.yaml
```

Or use the launcher script:

```bash
# From master node, using pdsh or similar
pdsh -w node[0-3] "cd /home/ubuntu/distributed_training_llm && \
    torchrun --nnodes=4 --nproc_per_node=1 --node_rank=\$(hostname | grep -o '[0-9]') \
    --master_addr=10.0.1.10 --master_port=29500 \
    hybrid_parallelism/train.py --config configs/hybrid_8gpu.yaml"
```

### Option B: Using AWS ParallelCluster (Recommended for Production)

AWS ParallelCluster automates cluster creation and management.

#### Step 1: Install ParallelCluster

```bash
pip install aws-parallelcluster
```

#### Step 2: Create Cluster Config

```yaml
# cluster-config.yaml
Region: us-east-1
Image:
  Os: ubuntu2004
HeadNode:
  InstanceType: t3.medium
  Networking:
    SubnetId: subnet-xxxxx
  Ssh:
    KeyName: llm-training-key
Scheduling:
  Scheduler: slurm
  SlurmQueues:
    - Name: gpu-queue
      ComputeResources:
        - Name: p3-2xlarge
          InstanceType: p3.2xlarge
          MinCount: 0
          MaxCount: 8
          Efa:
            Enabled: false
      Networking:
        SubnetIds:
          - subnet-xxxxx
        PlacementGroup:
          Enabled: true
SharedStorage:
  - MountDir: /shared
    Name: shared-storage
    StorageType: Efs
```

#### Step 3: Create Cluster

```bash
pcluster create-cluster --cluster-name llm-cluster --cluster-configuration cluster-config.yaml
```

#### Step 4: Submit Training Job

```bash
# SSH to head node
pcluster ssh --cluster-name llm-cluster

# Create SLURM job script
cat > train_job.sh << 'EOF'
#!/bin/bash
#SBATCH --job-name=llm-training
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --partition=gpu-queue
#SBATCH --time=24:00:00
#SBATCH --output=training_%j.log

# Get master address
MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)

# Run training
srun torchrun \
    --nnodes=$SLURM_NNODES \
    --nproc_per_node=1 \
    --node_rank=$SLURM_NODEID \
    --master_addr=$MASTER_ADDR \
    --master_port=29500 \
    hybrid_parallelism/train.py --config configs/hybrid_8gpu.yaml
EOF

# Submit job
sbatch train_job.sh
```

---

## EFA Networking

Elastic Fabric Adapter (EFA) provides high-bandwidth, low-latency networking essential for multi-node training.

### EFA-Enabled Instances

- p3.16xlarge
- p4d.24xlarge
- p4de.24xlarge
- p5.48xlarge
- g5.48xlarge

### Step 1: Launch EFA-Enabled Instance

```bash
# Create network interface with EFA
NETWORK_INTERFACE_ID=$(aws ec2 create-network-interface \
    --subnet-id $SUBNET_ID \
    --groups $SG_ID \
    --interface-type efa \
    --query 'NetworkInterface.NetworkInterfaceId' \
    --output text)

# Launch instance with EFA
aws ec2 run-instances \
    --image-id $AMI_ID \
    --instance-type p4d.24xlarge \
    --key-name llm-training-key \
    --network-interfaces "NetworkInterfaceId=$NETWORK_INTERFACE_ID,DeviceIndex=0" \
    --placement "GroupName=llm-cluster"
```

### Step 2: Install EFA Software

```bash
# On each instance
curl -O https://efa-installer.amazonaws.com/aws-efa-installer-latest.tar.gz
tar -xf aws-efa-installer-latest.tar.gz
cd aws-efa-installer
sudo ./efa_installer.sh -y

# Verify installation
fi_info -p efa
```

### Step 3: Configure Environment

Add to `~/.bashrc` or training script:

```bash
# EFA Environment Variables
export FI_PROVIDER=efa
export FI_EFA_USE_DEVICE_RDMA=1
export FI_EFA_FORK_SAFE=1

# NCCL Settings for EFA
export NCCL_DEBUG=INFO
export NCCL_PROTO=simple
export NCCL_TREE_THRESHOLD=0
export NCCL_IB_DISABLE=0

# Optimal for large clusters
export NCCL_MIN_NCHANNELS=4
export NCCL_SOCKET_IFNAME=eth0

# Timeout settings
export NCCL_TIMEOUT=3600
export TORCH_NCCL_BLOCKING_WAIT=1
```

---

## Storage Configuration

### EBS (Elastic Block Storage)

For local storage on each instance:

```bash
# Launch with larger EBS
aws ec2 run-instances \
    ... \
    --block-device-mappings '[
        {"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":500,"VolumeType":"gp3","Iops":10000,"Throughput":500}}
    ]'
```

### EFS (Elastic File System)

For shared storage across nodes:

```bash
# Create EFS
EFS_ID=$(aws efs create-file-system \
    --performance-mode generalPurpose \
    --throughput-mode bursting \
    --encrypted \
    --query 'FileSystemId' \
    --output text)

# Create mount target in each subnet
aws efs create-mount-target \
    --file-system-id $EFS_ID \
    --subnet-id $SUBNET_ID \
    --security-groups $SG_ID

# Mount on each instance
sudo mkdir -p /shared
sudo mount -t efs $EFS_ID:/ /shared
```

### S3 for Checkpoints

```bash
# In your training config
s3_bucket: "your-checkpoint-bucket"

# Or via CLI
aws s3 cp checkpoint.pt s3://your-bucket/checkpoints/
aws s3 sync ./outputs s3://your-bucket/outputs/
```

---

## Running Training

### Basic Launch Script

Create `launch_training.sh`:

```bash
#!/bin/bash
set -ex

# Configuration
NNODES=${NNODES:-4}
GPUS_PER_NODE=${GPUS_PER_NODE:-1}
MASTER_ADDR=${MASTER_ADDR:-$(hostname -i)}
MASTER_PORT=${MASTER_PORT:-29500}
NODE_RANK=${NODE_RANK:-0}
CONFIG=${CONFIG:-configs/hybrid_8gpu.yaml}

# Calculate world size
WORLD_SIZE=$((NNODES * GPUS_PER_NODE))

echo "Starting training on node $NODE_RANK of $NNODES"
echo "Master: $MASTER_ADDR:$MASTER_PORT"
echo "World size: $WORLD_SIZE"

# Set environment
export CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((GPUS_PER_NODE-1)))
export OMP_NUM_THREADS=4

# EFA settings (if available)
if command -v fi_info &> /dev/null && fi_info -p efa &> /dev/null; then
    echo "EFA detected, enabling..."
    export FI_PROVIDER=efa
    export FI_EFA_USE_DEVICE_RDMA=1
    export NCCL_DEBUG=INFO
fi

# Launch training
torchrun \
    --nnodes=$NNODES \
    --nproc_per_node=$GPUS_PER_NODE \
    --node_rank=$NODE_RANK \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    hybrid_parallelism/train.py \
    --config $CONFIG \
    "$@"
```

### Multi-Node Launch with pdsh

```bash
# From master node
export MASTER_ADDR=$(hostname -i)
export NNODES=4

# Launch on all nodes
pdsh -w node[0-3] "cd /home/ubuntu/distributed_training_llm && \
    NODE_RANK=\$(echo \$HOSTNAME | grep -oP '\d+') \
    MASTER_ADDR=$MASTER_ADDR \
    NNODES=$NNODES \
    ./launch_training.sh"
```

---

## Cost Optimization

### 1. Use Spot Instances

```bash
# Request spot instances (70% savings)
aws ec2 run-instances \
    --instance-type p3.2xlarge \
    --instance-market-options '{"MarketType":"spot","SpotOptions":{"MaxPrice":"1.50"}}' \
    ...
```

### 2. Use Spot Fleet for Multi-Node

```bash
# Create spot fleet request
aws ec2 request-spot-fleet \
    --spot-fleet-request-config '{
        "IamFleetRole": "arn:aws:iam::YOUR_ACCOUNT:role/aws-ec2-spot-fleet-role",
        "TargetCapacity": 4,
        "SpotPrice": "5.00",
        "LaunchSpecifications": [{
            "ImageId": "'$AMI_ID'",
            "InstanceType": "p3.2xlarge",
            "KeyName": "llm-training-key",
            "SecurityGroups": [{"GroupId": "'$SG_ID'"}]
        }]
    }'
```

### 3. Auto-Terminate Idle Instances

```bash
# Add to crontab
# Terminate if idle for 30 minutes
*/5 * * * * /home/ubuntu/check_idle.sh
```

```bash
# check_idle.sh
#!/bin/bash
IDLE_THRESHOLD=1800  # 30 minutes

GPU_UTIL=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)

if [ "$GPU_UTIL" -lt 5 ]; then
    IDLE_TIME=$((IDLE_TIME + 300))
    if [ "$IDLE_TIME" -gt "$IDLE_THRESHOLD" ]; then
        sudo shutdown -h now
    fi
else
    IDLE_TIME=0
fi
echo $IDLE_TIME > /tmp/idle_time
```

### 4. Use Reserved Instances for Long Training

For training runs > 1 month, consider Reserved Instances (30-60% savings).

### Cost Estimation

| Configuration | Instance | Nodes | Spot/hr | Daily | Weekly |
|---------------|----------|-------|---------|-------|--------|
| Dev | g5.xlarge | 1 | $0.30 | $7.20 | $50 |
| Small | p3.2xlarge | 4 | $3.68 | $88 | $620 |
| Medium | p3.8xlarge | 2 | $7.34 | $176 | $1,230 |
| Large | p4d.24xlarge | 4 | $39.32 | $944 | $6,600 |

---

## Troubleshooting

### Common Issues

#### 1. NCCL Timeout

```bash
# Symptoms: "NCCL timeout" errors
# Solutions:
export NCCL_TIMEOUT=3600
export NCCL_DEBUG=INFO
export TORCH_NCCL_BLOCKING_WAIT=1
```

#### 2. CUDA Out of Memory

```bash
# Reduce batch size
--batch-size 2

# Enable gradient checkpointing
--activation-checkpointing

# Use mixed precision
--bf16 or --fp16
```

#### 3. Nodes Can't Communicate

```bash
# Check security group allows all traffic between nodes
# Verify private IPs are reachable
ping <other-node-private-ip>

# Check firewall
sudo ufw status
sudo ufw disable  # If necessary
```

#### 4. EFA Not Working

```bash
# Verify EFA installation
fi_info -p efa

# Check if instance supports EFA
# (only p3.16xlarge, p4d, p5 support EFA)

# Reinstall EFA
cd aws-efa-installer
sudo ./efa_installer.sh -y --skip-kmod  # If kernel module issues
```

#### 5. Spot Instance Interrupted

```bash
# Handle interruption gracefully
# Check for termination notice
curl -s http://169.254.169.254/latest/meta-data/spot/instance-action

# Save checkpoint before termination
# Add to training script:
import signal
def handle_sigterm(signum, frame):
    trainer.save_checkpoint("emergency_checkpoint.pt")
    sys.exit(0)
signal.signal(signal.SIGTERM, handle_sigterm)
```

### Debugging Commands

```bash
# Check GPU status
nvidia-smi

# Check network interfaces
ifconfig -a
ip addr show

# Check NCCL communication
NCCL_DEBUG=INFO python -c "import torch.distributed as dist; dist.init_process_group('nccl')"

# Monitor GPU usage during training
watch -n 1 nvidia-smi

# Check instance metadata
curl http://169.254.169.254/latest/meta-data/
```

---

## Quick Reference

### Environment Variables Cheat Sheet

```bash
# PyTorch Distributed
export MASTER_ADDR=10.0.1.10
export MASTER_PORT=29500
export WORLD_SIZE=8
export RANK=0
export LOCAL_RANK=0

# NCCL
export NCCL_DEBUG=INFO
export NCCL_TIMEOUT=3600
export NCCL_IB_DISABLE=0

# EFA
export FI_PROVIDER=efa
export FI_EFA_USE_DEVICE_RDMA=1

# CUDA
export CUDA_VISIBLE_DEVICES=0,1,2,3
```

### Useful Commands

```bash
# Launch single node, 4 GPUs
torchrun --nproc_per_node=4 train.py

# Launch 4 nodes, 1 GPU each
torchrun --nnodes=4 --nproc_per_node=1 --node_rank=$RANK --master_addr=$MASTER train.py

# Estimate costs
python scripts/launch_aws.py --estimate-cost --instance-type p3.2xlarge --num-nodes 4 --hours 24

# Sync checkpoints to S3
aws s3 sync ./outputs s3://bucket/outputs/ --exclude "*.tmp"
```

---

## Support

For issues specific to this training pipeline, open an issue on the repository.

For AWS-specific issues:
- [AWS EC2 Documentation](https://docs.aws.amazon.com/ec2/)
- [AWS ParallelCluster Guide](https://docs.aws.amazon.com/parallelcluster/)
- [EFA Documentation](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/efa.html)
