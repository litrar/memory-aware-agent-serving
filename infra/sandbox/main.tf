# Small personal-account exercise, independent of the course/GPU deployment.
terraform {
  required_version = ">= 1.5"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

variable "expected_account_id" {
  description = "Your PERSONAL AWS account ID, not the course account ID."
  type        = string
  validation {
    condition     = can(regex("^[0-9]{12}$", var.expected_account_id))
    error_message = "Enter your personal 12-digit AWS account ID."
  }
}

variable "region" {
  type    = string
  default = "us-east-2"
}

variable "ssh_cidr" {
  description = "Your current public IPv4 followed by /32."
  type        = string
  validation {
    condition     = can(cidrnetmask(var.ssh_cidr)) && endswith(var.ssh_cidr, "/32")
    error_message = "Use a single public IPv4 address followed by /32."
  }
}

variable "ssh_public_key_path" {
  description = "Path to a local PUBLIC key; the private key stays on your Mac."
  type        = string
}

provider "aws" {
  region              = var.region
  profile             = "terraform-personal"
  allowed_account_ids = [var.expected_account_id]
}

data "aws_vpc" "default" {
  default = true
}

data "aws_ami" "linux" {
  most_recent = true
  owners      = ["amazon"]
  filter {
    name   = "name"
    values = ["al2023-ami-2023.*-kernel-6.1-x86_64"]
  }
  filter {
    name   = "root-device-type"
    values = ["ebs"]
  }
}

resource "aws_key_pair" "sandbox" {
  key_name_prefix = "terraform-personal-"
  public_key      = file(pathexpand(var.ssh_public_key_path))
}

resource "aws_security_group" "sandbox" {
  name_prefix = "terraform-personal-"
  description = "Personal Terraform exercise: SSH from this Mac only"
  vpc_id      = data.aws_vpc.default.id
  ingress {
    from_port   = 22
    to_port     = 22
    protocol    = "tcp"
    cidr_blocks = [var.ssh_cidr]
  }
  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_instance" "sandbox" {
  ami                         = data.aws_ami.linux.id
  instance_type               = "t3.micro"
  key_name                    = aws_key_pair.sandbox.key_name
  vpc_security_group_ids      = [aws_security_group.sandbox.id]
  associate_public_ip_address = true
  root_block_device {
    volume_type           = "gp3"
    volume_size           = 8
    delete_on_termination = true
  }
  metadata_options {
    http_tokens = "required"
  }
  credit_specification {
    cpu_credits = "standard"
  }
  tags = {
    Name = "terraform-personal-sandbox"
  }
}

output "instance_id" {
  value = aws_instance.sandbox.id
}

output "public_ip" {
  value = aws_instance.sandbox.public_ip
}
