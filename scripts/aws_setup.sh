#!/bin/bash
#
# AWS Infrastructure Setup Script for Distributed LLM Training
#
# This script automates the creation of:
# - IAM roles and instance profiles
# - Security groups
# - Key pairs
# - S3 bucket for checkpoints
# - Optional: EC2 instances
#
# Usage:
#   ./scripts/aws_setup.sh [OPTIONS]
#
# Options:
#   --region REGION       AWS region (default: us-east-1)
#   --prefix PREFIX       Resource name prefix (default: llm-training)
#   --create-instance     Also create an EC2 instance
#   --instance-type TYPE  Instance type (default: g5.xlarge)
#   --use-spot            Use spot instances
#   --cleanup             Remove all created resources
#   --help                Show this help message
#

set -e

# Default configuration
REGION="us-east-1"
PREFIX="llm-training"
CREATE_INSTANCE=false
INSTANCE_TYPE="g5.xlarge"
USE_SPOT=false
CLEANUP=false

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --region)
            REGION="$2"
            shift 2
            ;;
        --prefix)
            PREFIX="$2"
            shift 2
            ;;
        --create-instance)
            CREATE_INSTANCE=true
            shift
            ;;
        --instance-type)
            INSTANCE_TYPE="$2"
            shift 2
            ;;
        --use-spot)
            USE_SPOT=true
            shift
            ;;
        --cleanup)
            CLEANUP=true
            shift
            ;;
        --help)
            head -30 "$0" | tail -25
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            exit 1
            ;;
    esac
done

# Resource names
ROLE_NAME="${PREFIX}-role"
PROFILE_NAME="${PREFIX}-profile"
SG_NAME="${PREFIX}-sg"
KEY_NAME="${PREFIX}-key"
BUCKET_NAME="${PREFIX}-checkpoints-$(date +%s)"
PLACEMENT_GROUP="${PREFIX}-cluster"

# Helper functions
log_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

check_aws_cli() {
    if ! command -v aws &> /dev/null; then
        log_error "AWS CLI not found. Please install it first."
        echo "  macOS: brew install awscli"
        echo "  Linux: pip install awscli"
        exit 1
    fi

    if ! aws sts get-caller-identity &> /dev/null; then
        log_error "AWS CLI not configured. Run 'aws configure' first."
        exit 1
    fi

    log_info "AWS CLI configured for account: $(aws sts get-caller-identity --query Account --output text)"
}

cleanup_resources() {
    log_info "Cleaning up resources with prefix: $PREFIX"

    # Terminate instances
    INSTANCE_IDS=$(aws ec2 describe-instances \
        --filters "Name=tag:Project,Values=$PREFIX" "Name=instance-state-name,Values=running,stopped" \
        --query 'Reservations[].Instances[].InstanceId' \
        --output text 2>/dev/null || echo "")

    if [ -n "$INSTANCE_IDS" ]; then
        log_info "Terminating instances: $INSTANCE_IDS"
        aws ec2 terminate-instances --instance-ids $INSTANCE_IDS
        aws ec2 wait instance-terminated --instance-ids $INSTANCE_IDS
    fi

    # Delete security group
    SG_ID=$(aws ec2 describe-security-groups \
        --filters "Name=group-name,Values=$SG_NAME" \
        --query 'SecurityGroups[0].GroupId' \
        --output text 2>/dev/null || echo "None")

    if [ "$SG_ID" != "None" ] && [ -n "$SG_ID" ]; then
        log_info "Deleting security group: $SG_ID"
        aws ec2 delete-security-group --group-id $SG_ID 2>/dev/null || true
    fi

    # Delete key pair
    if aws ec2 describe-key-pairs --key-names $KEY_NAME &>/dev/null; then
        log_info "Deleting key pair: $KEY_NAME"
        aws ec2 delete-key-pair --key-name $KEY_NAME
        rm -f ~/.ssh/${KEY_NAME}.pem
    fi

    # Delete instance profile and role
    if aws iam get-instance-profile --instance-profile-name $PROFILE_NAME &>/dev/null; then
        log_info "Deleting instance profile: $PROFILE_NAME"
        aws iam remove-role-from-instance-profile \
            --instance-profile-name $PROFILE_NAME \
            --role-name $ROLE_NAME 2>/dev/null || true
        aws iam delete-instance-profile --instance-profile-name $PROFILE_NAME
    fi

    if aws iam get-role --role-name $ROLE_NAME &>/dev/null; then
        log_info "Deleting IAM role: $ROLE_NAME"
        # Detach policies
        for policy in $(aws iam list-attached-role-policies --role-name $ROLE_NAME --query 'AttachedPolicies[].PolicyArn' --output text); do
            aws iam detach-role-policy --role-name $ROLE_NAME --policy-arn $policy
        done
        aws iam delete-role --role-name $ROLE_NAME
    fi

    # Delete placement group
    if aws ec2 describe-placement-groups --group-names $PLACEMENT_GROUP &>/dev/null; then
        log_info "Deleting placement group: $PLACEMENT_GROUP"
        aws ec2 delete-placement-group --group-name $PLACEMENT_GROUP 2>/dev/null || true
    fi

    log_info "Cleanup complete!"
}

create_iam_resources() {
    log_info "Creating IAM role and instance profile..."

    # Check if role exists
    if aws iam get-role --role-name $ROLE_NAME &>/dev/null; then
        log_warn "IAM role $ROLE_NAME already exists, skipping..."
        return
    fi

    # Create trust policy
    cat > /tmp/trust-policy.json << EOF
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

    # Create role
    aws iam create-role \
        --role-name $ROLE_NAME \
        --assume-role-policy-document file:///tmp/trust-policy.json \
        --description "Role for LLM distributed training" \
        --output text

    # Attach policies
    aws iam attach-role-policy \
        --role-name $ROLE_NAME \
        --policy-arn arn:aws:iam::aws:policy/AmazonS3FullAccess

    aws iam attach-role-policy \
        --role-name $ROLE_NAME \
        --policy-arn arn:aws:iam::aws:policy/CloudWatchLogsFullAccess

    # Create instance profile
    aws iam create-instance-profile --instance-profile-name $PROFILE_NAME
    aws iam add-role-to-instance-profile \
        --instance-profile-name $PROFILE_NAME \
        --role-name $ROLE_NAME

    # Wait for profile to be ready
    sleep 10

    log_info "Created IAM role: $ROLE_NAME"
    log_info "Created instance profile: $PROFILE_NAME"
}

create_key_pair() {
    log_info "Creating SSH key pair..."

    if aws ec2 describe-key-pairs --key-names $KEY_NAME &>/dev/null; then
        log_warn "Key pair $KEY_NAME already exists, skipping..."
        return
    fi

    aws ec2 create-key-pair \
        --key-name $KEY_NAME \
        --query 'KeyMaterial' \
        --output text > ~/.ssh/${KEY_NAME}.pem

    chmod 400 ~/.ssh/${KEY_NAME}.pem

    log_info "Created key pair: $KEY_NAME"
    log_info "Private key saved to: ~/.ssh/${KEY_NAME}.pem"
}

create_security_group() {
    log_info "Creating security group..."

    # Get VPC ID
    VPC_ID=$(aws ec2 describe-vpcs \
        --filters "Name=isDefault,Values=true" \
        --query "Vpcs[0].VpcId" \
        --output text)

    if [ "$VPC_ID" == "None" ]; then
        log_error "No default VPC found. Please create one or specify a VPC ID."
        exit 1
    fi

    # Check if SG exists
    EXISTING_SG=$(aws ec2 describe-security-groups \
        --filters "Name=group-name,Values=$SG_NAME" \
        --query 'SecurityGroups[0].GroupId' \
        --output text 2>/dev/null || echo "None")

    if [ "$EXISTING_SG" != "None" ] && [ -n "$EXISTING_SG" ]; then
        log_warn "Security group $SG_NAME already exists: $EXISTING_SG"
        SG_ID=$EXISTING_SG
        return
    fi

    # Create security group
    SG_ID=$(aws ec2 create-security-group \
        --group-name $SG_NAME \
        --description "Security group for distributed LLM training" \
        --vpc-id $VPC_ID \
        --query 'GroupId' \
        --output text)

    # Add rules
    # SSH — restrict to the caller's public IP by default. Override with SSH_CIDR
    # (e.g. your VPN CIDR) if needed. NEVER widen this to 0.0.0.0/0 in production:
    # exposing port 22 to the internet invites continuous brute-force traffic.
    SSH_CIDR="${SSH_CIDR:-$(curl -fsS https://checkip.amazonaws.com)/32}"
    aws ec2 authorize-security-group-ingress \
        --group-id $SG_ID \
        --protocol tcp \
        --port 22 \
        --cidr "$SSH_CIDR"

    # PyTorch distributed
    aws ec2 authorize-security-group-ingress \
        --group-id $SG_ID \
        --protocol tcp \
        --port 29400-29500 \
        --source-group $SG_ID

    # All TCP within group (for NCCL)
    aws ec2 authorize-security-group-ingress \
        --group-id $SG_ID \
        --protocol tcp \
        --port 0-65535 \
        --source-group $SG_ID

    # All UDP within group (for NCCL)
    aws ec2 authorize-security-group-ingress \
        --group-id $SG_ID \
        --protocol udp \
        --port 0-65535 \
        --source-group $SG_ID

    log_info "Created security group: $SG_ID"
}

create_s3_bucket() {
    log_info "Creating S3 bucket for checkpoints..."

    if aws s3api head-bucket --bucket $BUCKET_NAME 2>/dev/null; then
        log_warn "Bucket $BUCKET_NAME already exists, skipping..."
        return
    fi

    if [ "$REGION" == "us-east-1" ]; then
        aws s3api create-bucket --bucket $BUCKET_NAME
    else
        aws s3api create-bucket \
            --bucket $BUCKET_NAME \
            --create-bucket-configuration LocationConstraint=$REGION
    fi

    # Enable versioning
    aws s3api put-bucket-versioning \
        --bucket $BUCKET_NAME \
        --versioning-configuration Status=Enabled

    log_info "Created S3 bucket: $BUCKET_NAME"
}

create_placement_group() {
    log_info "Creating placement group for low-latency networking..."

    if aws ec2 describe-placement-groups --group-names $PLACEMENT_GROUP &>/dev/null; then
        log_warn "Placement group $PLACEMENT_GROUP already exists, skipping..."
        return
    fi

    aws ec2 create-placement-group \
        --group-name $PLACEMENT_GROUP \
        --strategy cluster

    log_info "Created placement group: $PLACEMENT_GROUP"
}

get_ami_id() {
    log_info "Finding latest Deep Learning AMI..."

    AMI_ID=$(aws ec2 describe-images \
        --owners amazon \
        --filters "Name=name,Values=Deep Learning AMI GPU PyTorch*Ubuntu 20.04*" \
        --query 'sort_by(Images, &CreationDate)[-1].ImageId' \
        --output text)

    if [ "$AMI_ID" == "None" ] || [ -z "$AMI_ID" ]; then
        # Fallback to generic Ubuntu AMI
        AMI_ID=$(aws ec2 describe-images \
            --owners amazon \
            --filters "Name=name,Values=ubuntu/images/hvm-ssd/ubuntu-focal-20.04-amd64-server-*" \
            --query 'sort_by(Images, &CreationDate)[-1].ImageId' \
            --output text)
    fi

    log_info "Using AMI: $AMI_ID"
}

create_instance() {
    log_info "Creating EC2 instance..."

    get_ami_id

    # Get subnet
    SUBNET_ID=$(aws ec2 describe-subnets \
        --filters "Name=vpc-id,Values=$VPC_ID" "Name=default-for-az,Values=true" \
        --query 'Subnets[0].SubnetId' \
        --output text)

    # Build launch command
    LAUNCH_CMD="aws ec2 run-instances \
        --image-id $AMI_ID \
        --instance-type $INSTANCE_TYPE \
        --key-name $KEY_NAME \
        --security-group-ids $SG_ID \
        --subnet-id $SUBNET_ID \
        --iam-instance-profile Name=$PROFILE_NAME \
        --block-device-mappings '[{\"DeviceName\":\"/dev/sda1\",\"Ebs\":{\"VolumeSize\":200,\"VolumeType\":\"gp3\"}}]' \
        --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=${PREFIX}-dev},{Key=Project,Value=${PREFIX}}]' \
        --query 'Instances[0].InstanceId' \
        --output text"

    if $USE_SPOT; then
        LAUNCH_CMD="$LAUNCH_CMD --instance-market-options '{\"MarketType\":\"spot\"}'"
    fi

    INSTANCE_ID=$(eval $LAUNCH_CMD)

    log_info "Launched instance: $INSTANCE_ID"
    log_info "Waiting for instance to be running..."

    aws ec2 wait instance-running --instance-ids $INSTANCE_ID

    PUBLIC_IP=$(aws ec2 describe-instances \
        --instance-ids $INSTANCE_ID \
        --query 'Reservations[0].Instances[0].PublicIpAddress' \
        --output text)

    log_info "Instance is running!"
    log_info "Public IP: $PUBLIC_IP"
    log_info ""
    log_info "Connect with:"
    log_info "  ssh -i ~/.ssh/${KEY_NAME}.pem ubuntu@$PUBLIC_IP"
}

print_summary() {
    echo ""
    echo "========================================"
    echo "       AWS Setup Complete!"
    echo "========================================"
    echo ""
    echo "Resources created:"
    echo "  IAM Role:         $ROLE_NAME"
    echo "  Instance Profile: $PROFILE_NAME"
    echo "  Security Group:   $SG_ID"
    echo "  Key Pair:         $KEY_NAME (saved to ~/.ssh/${KEY_NAME}.pem)"
    echo "  S3 Bucket:        $BUCKET_NAME"
    echo "  Placement Group:  $PLACEMENT_GROUP"

    if [ -n "$INSTANCE_ID" ]; then
        echo "  Instance:         $INSTANCE_ID ($PUBLIC_IP)"
    fi

    echo ""
    echo "Next steps:"
    echo "  1. Launch instances manually or use --create-instance flag"
    echo "  2. SSH into your instance and clone the training repo"
    echo "  3. Run training with torchrun"
    echo ""
    echo "Example commands:"
    echo "  # Launch development instance"
    echo "  $0 --create-instance --instance-type g5.xlarge --use-spot"
    echo ""
    echo "  # Connect to instance"
    echo "  ssh -i ~/.ssh/${KEY_NAME}.pem ubuntu@<PUBLIC_IP>"
    echo ""
    echo "  # Run training"
    echo "  torchrun --nproc_per_node=4 hybrid_parallelism/train.py --config configs/dev_4gpu.yaml"
    echo ""

    # Save configuration
    cat > ~/.${PREFIX}-config << EOF
REGION=$REGION
ROLE_NAME=$ROLE_NAME
PROFILE_NAME=$PROFILE_NAME
SG_ID=$SG_ID
KEY_NAME=$KEY_NAME
BUCKET_NAME=$BUCKET_NAME
PLACEMENT_GROUP=$PLACEMENT_GROUP
AMI_ID=$AMI_ID
VPC_ID=$VPC_ID
EOF

    log_info "Configuration saved to ~/.${PREFIX}-config"
}

# Main execution
main() {
    check_aws_cli

    if $CLEANUP; then
        cleanup_resources
        exit 0
    fi

    log_info "Setting up AWS infrastructure in region: $REGION"
    log_info "Resource prefix: $PREFIX"

    create_iam_resources
    create_key_pair
    create_security_group
    create_s3_bucket
    create_placement_group

    if $CREATE_INSTANCE; then
        create_instance
    fi

    print_summary
}

main
